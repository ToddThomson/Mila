/**
 * @file Agent.ixx
 * @brief An installed model at work in a program: the conversation, its tools and the loop that runs their calls.
 *
 * See Specifications/Direction/Direction.md section 4 and Specifications/Agents/ToolCalling.md.
 */

export module Agents.Agent;

import std;
import nlohmann.json;
import Compute.DeviceType;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.GenerateParams;
import Dnn.SamplingParams;
import Dnn.GenerateStatus;
import Dnn.TensorTypes;
import Dnn.Models.Conversation.Protocol;
import Data.BpeTokenizer;
import Deployment.Plan;
import Deployment.Request;
import Deployment.Plan;
import Deployment.InstalledModel;
import Distribution.ModelStore;
import Distribution.SamplingRecommendation;
import Distribution.FamilySampling;
import Deployment.ModelHandle;
import Dnn.PreparedImage;
import Dnn.Models.Conversation.Content;
import Agents.Tool;
import Agents.ToolQuestion;
import Agents.ToolAnswer;
import Agents.ToolDecision;
import Agents.ToolOutcome;
import Agents.ResultRoom;
import Agents.ToolGate;
import Agents.AgentEvent;
import Agents.AgentLimits;
import Agents.CompactionOutcome;
import Agents.CompactionPolicy;
import Agents.Response;
import Agents.Session;
import Agents.SamplingOverride;
import Agents.SharedModel;
import Agents.TurnPriority;
import Deployment.OpenRefusal;
import Deployment.OpenRefusedError;

namespace Mila::Agents
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Distribution;

    /// The time one response may take, which stops the response when it runs out.
    class ResponseClock;

    /**
     * @brief A model named by its store name, and a session: its conversation, and the calls the model makes in it.
     *
     * Through an agent the application never runs a call itself: its session holds the tools and a way to ask the
     * person, and the agent parses each call, asks, runs it and gives the model its result. Family-blind: everything
     * a model does differently comes from its handle. A response is one virtual call into the model per round, and
     * runs within the session's limits (AgentLimits).
     *
     * An agent ends with its model; its session does not. Another model, or the same one at another context, is
     * another agent created from the session `release` gives back (Direction.md 4.3).
     *
     * Names no device and no precision: the handle chooses both when the model opens (ModelHandle.md 10.7).
     */
    export class Agent
    {
    public:

        using Handle = ModelHandle;
        using EventSink = std::function<void( const AgentEvent& )>;

        /**
         * @brief Whether a name would open as an agent, loading nothing: the reason it would not, or nothing when it
         *        would. What create refuses before it reads a file, so a program can ask before it releases a model.
         */
        [[nodiscard]] static std::optional<OpenRefusal> check(
            std::string_view name, const Deployment::Request& request = {}, const ModelStore& store = ModelStore{} );

        /**
         * @brief Open an installed model on the best plan for the request, ready to converse in the session.
         *
         * The session is moved from only once the model has opened: a create that throws leaves the caller's session
         * as it was, conversation included.
         *
         * @throws OpenRefusedError       for every refusal check gives, before anything is loaded.
         * @throws Deployment::RefusedError as Handle::open.
         */
        static Agent create( std::string_view name, const Deployment::Request& request = {}, Session&& session = {},
            const ModelStore& store = ModelStore{} );

        /// create, on a plan already made for the model (Handle::planFor), planning nothing.
        static Agent create( std::string_view name, const Deployment::Plan& plan, Session&& session = {},
            const ModelStore& store = ModelStore{} );

        /**
         * @brief An agent over a model already opened.
         *
         * The session's template variables the model's template does not accept are dropped from it, and named by
         * droppedTemplateVariables.
         *
         * @throws OpenRefusedError for a base model: it has no chat template to converse in.
         */
        explicit Agent( Handle handle, Session session = {} );

        /**
         * @brief An agent over a model other agents share, with its own session and saved state, generating at
         *        `priority` (SharedModel; AssistantMasterSession.md 8.3).
         *
         * Each generation waits its turn on the device, and the agent's conversation goes on as if no other had run.
         * As the constructor above, its session's unaccepted template variables are dropped.
         *
         * @throws OpenRefusedError for a base model.
         */
        Agent( std::shared_ptr<SharedModel> model, Session session = {}, TurnPriority priority = TurnPriority::WhenIdle );

        Agent( Agent&& ) noexcept = default;
        Agent& operator=( Agent&& ) noexcept = default;

        /**
         * @brief Give the session back, the agent's place at the model freed before it returns: the model too when no
         *        other agent shares it, so the next model is planned against a device that no longer holds this one.
         *        Nothing is left to call.
         */
        [[nodiscard]] Session release() &&;

        /// What the program gave the agent, and the conversation: change it between responses.
        [[nodiscard]] Session& session() noexcept;

        [[nodiscard]] const Session& session() const noexcept;

        /// The template variables the session asked for that this model's template does not accept, dropped from it
        /// when the agent was created.
        [[nodiscard]] std::span<const std::string> droppedTemplateVariables() const noexcept;

        /**
         * @brief Set one of the chat template's own variables in the session, such as its thinking switch, checked
         *        against this model's template at once.
         *
         * A variable not set takes the template's default. The variables are the model's and differ between
         * models: what one accepts is on `model().protocol()->templateVariables()`.
         *
         * @throws std::invalid_argument for a name or value the template does not accept.
         */
        Agent& withTemplateVariable( std::string name, std::string value ) &;

        Agent&& withTemplateVariable( std::string name, std::string value ) &&;

        /**
         * @brief Set every one of the chat template's variables at once; a variable not named takes its default.
         *
         * @throws std::invalid_argument for a name or value the template does not accept, leaving the variables
         *         as they were.
         */
        Agent& withTemplateVariables( std::map<std::string, std::string> variables ) &;

        Agent&& withTemplateVariables( std::map<std::string, std::string> variables ) &&;

        /**
         * @brief The prompt a response to this message would begin from, the system prompt and tools included.
         *
         * Nothing joins the conversation; what it measures is what the next response would prefill.
         *
         * @throws std::invalid_argument for a template variable the session asks for that the template does not
         *         accept.
         */
        [[nodiscard]] Conversation::Prompt prompt( const Conversation::Content& message = {} ) const;

        /// The tokens of prompt( message ), and as it throws.
        [[nodiscard]] dim_t promptTokens( const Conversation::Content& message = {} ) const;

        /**
         * @brief A prompt's pictures as the model reads them, in order, for GenerateParams::images: a program that runs a
         *        prompt of the agent's on the model itself gives them with it. Copies share their pixels.
         *
         * @throws std::runtime_error when a picture's file cannot be decoded.
         */
        [[nodiscard]] std::vector<PreparedImage> preparedImages( const Conversation::Prompt& prompt );

        /**
         * @brief The tokens the conversation takes in the context now: the system prompt, the tools and every turn,
         *        as the template renders them, with no new message.
         *
         * Counted by encoding the whole conversation, so it costs a tokenizer pass over it: a program showing it as
         * a response runs reads `AgentEvent::prompt_tokens` instead.
         *
         * @throws std::invalid_argument for a template variable the session asks for that the template does not
         *         accept.
         */
        [[nodiscard]] dim_t contextTokens() const;

        /// The prompt length at which the session's compaction policy compacts the conversation here; empty when the
        /// session has no policy, or its summary has no room in this context.
        [[nodiscard]] std::optional<dim_t> compactionThreshold() const;

        /**
         * @brief Answer one message, running every call the model makes, until it gives its answer or a limit ends
         *        the response.
         *
         * Blocks on the caller's thread, reporting what happens through on_event as it happens. The message, each
         * round's reply and each call's result join the conversation. A round cut short -- by the context, the reply
         * tokens, the time or stop -- runs none of its calls, and every call the conversation holds keeps a result.
         *
         * The first round reads the conversation as the template renders it. Each round after it continues from
         * the reply as the model generated it, followed by the results as the template frames them, so the model
         * prefills only the results; a reply that left its last call open is rendered again instead.
         *
         * Under the session's compaction policy the conversation is compacted before the response, between its
         * rounds, and before a result would be cut, reported by events. A summary counts against the response's time
         * and not its reply tokens. After one fails, the response does not try again.
         *
         * A response that throws -- the GPU's memory taken by another application, say -- leaves the conversation as it
         * was before it, so the message can be sent again. Calls it already ran are not undone.
         *
         * A message may hold pictures, and text the person did not write (`Content::pasted`). Anything they pasted, dropped
         * or attached is outside content: the conversation is exposed by it as by a web page (ToolGate).
         *
         * @param message  What the user says: a string, or a list of strings and pictures (openImage).
         * @param on_event Every event in order; may be empty.
         * @param stop     Stops the reply; a call waiting for the person's answer does not run, and a call running is
         *                 asked to stop.
         * @throws std::invalid_argument for a message with a picture, to a model that takes none, before it joins.
         */
        Response respond( const Conversation::Content& message, const EventSink& on_event = {}, std::stop_token stop = {} );

        /**
         * @brief Answer one message, with what the program says before it in the program's own name: facts it vouches for,
         *        such as the day or where the person is working.
         *
         * `said` joins the conversation as a system turn, and the message follows it, so the message is the last thing read
         * and nothing before it changes. A model heeds a system turn most, so text from outside never belongs in it: what
         * somebody else wrote, such as a name, is quoted and kept short by the program. An empty `said` adds nothing.
         *
         * An empty message adds none: the reply then begins from what the program said, as when something happened that the
         * person did not write about.
         *
         * A template that renders no later system turn (`Protocol::rendersLaterSystemTurns`) is given the words at the end
         * of its first one, which reads the conversation again. Otherwise as respond.
         *
         * @throws std::invalid_argument when both are empty.
         */
        Response respond( const Conversation::Content& message, std::string_view said, const EventSink& on_event = {},
            std::stop_token stop = {} );

        /**
         * @brief Compact the conversation now, whatever the trigger, under the session's policy. Between responses.
         *
         * @param on_event Compaction's events; may be empty.
         * @param stop     Stops a summary being written, leaving the conversation as it was.
         * @throws std::logic_error when the session has no policy, which is what says how a summary is written.
         */
        CompactionOutcome compact( const EventSink& on_event = {}, std::stop_token stop = {} );

        /// The plan the model was loaded on.
        [[nodiscard]] const Deployment::Plan& plan() const noexcept;

        /// The model, and from it the typed model and its components. Shared, it is every agent's: generating
        /// through it directly bypasses the turns.
        [[nodiscard]] Handle& model() noexcept;

        [[nodiscard]] const Handle& model() const noexcept;

        /**
         * @brief Whether the model reasons before it answers, which keys the publisher's sampling.
         *
         * `enable_thinking` is the switch both templates that have one name it by; a model with a reasoning channel
         * and no switch always reasons.
         */
        [[nodiscard]] bool thinks() const;

        /**
         * @brief The sampling the next response runs at: each setting the session asks for, over the publisher's for
         *        the thinking in effect, over the sampler's neutral values.
         */
        [[nodiscard]] SamplingParams sampling() const;

    private:

        static constexpr std::string_view kStoppedResult = "The user stopped the reply before this tool call ran.";
        static constexpr std::string_view kStoppedWhileRunningResult =
            "The user stopped the reply while this tool call ran, so it may not have finished.";
        static constexpr std::string_view kOutOfTimeResult = "The response ran out of time before this tool call ran.";
        static constexpr std::string_view kOutOfTimeWhileRunningResult =
            "The response ran out of time while this tool call ran, so it may not have finished.";

        // A call that does not parse is kept in the history under a name of its own, since a template renders a
        // result only after a named call; Gemma 4's own template names a result it cannot place "unknown".
        static constexpr std::string_view kUnreadableCallName = "unknown";
        static constexpr std::string_view kUnreadableCallResult =
            "This tool call could not be read, so nothing ran. Make it again: the name of one of your tools, then its "
            "arguments.";

        // How the turn that replaces a history begins, which is also how a later compaction knows it for one.
        static constexpr std::string_view kSummaryHeading = "A summary of the conversation so far:";
        static constexpr std::string_view kImagesNote = "The pictures after the summary are the user's newest from that part.";
        static constexpr std::string_view kDescribeImages =
            " Say what each picture in the conversation shows, as far as the work needs it.";
        static constexpr std::string_view kTurnsDroppedNote =
            "Earlier turns of this conversation are gone, because no summary of them could be written.";

        [[nodiscard]] bool thinksWith( const std::map<std::string, std::string>& asked ) const;

        [[nodiscard]] SamplingParams samplingWith( const std::map<std::string, std::string>& variables ) const;

        static OpenRefusal baseModelRefusal( std::string_view name );

        void setTemplateVariable( std::string name, std::string value );

        void setTemplateVariables( std::map<std::string, std::string> variables );

        /// The response respond gives, without its guarantee for a response that throws.
        Response respondToMessage( const Conversation::Content& message, std::string_view said,
            const EventSink& on_event, std::stop_token stop );

        /// respondToMessage, leaving the conversation as it was when it throws.
        Response respondOrRestore( const Conversation::Content& message, std::string_view said,
            const EventSink& on_event, std::stop_token stop );

        /// Each variable the session asks for is checked alone, so one the template refuses takes no other with it.
        void dropUnacceptedTemplateVariables();

        [[nodiscard]] Handle& handle() const noexcept
        {
            return seat_->handle();
        }

        /// The most tokens a round may generate: the reply tokens the response has left, within the context left.
        std::optional<dim_t> roundBudget( const std::vector<std::int32_t>& tokens, dim_t generated ) const;

        /// A prompt and its tokens, which within a response are not always the encoding of its text, and the framing
        /// it was rendered with (framing()).
        struct RoundPrompt
        {
            Conversation::Prompt prompt;
            std::vector<std::int32_t> tokens;
            std::string framing;

            /// How many of the conversation's turns the template rendered, and where that rendering ends in the text
            /// and in the tokens: what follows is the response's own, as the model wrote it and the results after it.
            std::size_t rendered_turns = 0;
            std::size_t rendered_text = 0;
            std::size_t rendered_tokens = 0;
            std::size_t rendered_images = 0;
        };

        /**
         * @brief The prompt the next round begins from.
         *
         * After a reply that made calls, the reply as generated followed by the results answered so far, as the
         * template frames them after it: the model holds every token before the results, so nothing it read or
         * wrote is prefilled again. Otherwise the conversation as the template renders it.
         *
         * When the session's system prompt, tools or template variables changed while the calls were answered, as
         * when a call gives the program a folder whose tools it then offers, the turns before the response are
         * rendered again with the framing as it now stands, and the response follows them as it was written.
         * Continued unchanged, the round would read the framing the response began with, and the model could call a
         * tool it is never shown; rendered whole, Gemma 4's template puts a reply's text after its results and closes
         * the turn the model is still in.
         */
        RoundPrompt nextRound() const;

        /// What frames the conversation in a prompt as the session stands: the system prompt, the tools offered and
        /// the template variables, compared to tell whether a prompt rendered earlier still shows the session.
        std::string framing() const;

        /**
         * @brief Whether a reply's last call is closed as the template closes it, so the reply can stand in the
         *        next prompt as written. One left open is rendered again: the model never reads a call it did not
         *        finish followed by its result.
         */
        bool closesItsCalls( std::string_view reply ) const;

        /// The token that closes a thought, when the template's close is one token: what a held round holds back.
        std::optional<std::int32_t> reasoningCloseToken() const;

        Conversation::PromptOptions promptOptions() const;

        Conversation::Prompt render( std::span<const Conversation::Turn> history ) const;

        Conversation::Prompt render( std::span<const Conversation::Turn> history, const Conversation::PromptOptions& options ) const;

        /// The turns as this model's template takes them: later system turns joined to the first where it renders no other,
        /// and pictures named in words where it reads none.
        Conversation::Prompt formatTurns( std::vector<Conversation::Turn> turns, const Conversation::PromptOptions& options ) const;

        /// The tools as OpenAI-style function schemas, which every template reads and declares its own way.
        std::string toolsJson() const;

        std::vector<std::int32_t> encode( const Conversation::Prompt& prompt ) const;

        /**
         * @brief A picture as the model reads it, prepared once and kept while the conversation holds it.
         *
         * @throws std::runtime_error when its file cannot be decoded.
         */
        const PreparedImage& preparedImage( const Conversation::ImageContent& image );

        /// Let go of the prepared pictures the conversation no longer holds.
        void dropUnusedImages();

        /**
         * @brief The newest pictures of the turns a summary replaces, oldest first, which are carried after it: as many as
         *        take no more than a quarter of the prompt length that sets compaction off (Messages.md 7). Those of the message
         *        being answered are left to it.
         */
        std::vector<Conversation::Content::Part> carriedImages( std::span<const Conversation::Turn> replaced,
            const Conversation::Content* message, const CompactionPolicy& policy );

        /**
         * @brief How many of a prompt's first tokens every conversation of this session begins with: the system prompt
         *        and the tools as the template writes them, up to the first message's own words.
         *
         * Compared in tokens, against the prompt of a message no person writes, so no template has to say where it ends.
         */
        [[nodiscard]] dim_t sharedPrefix( const RoundPrompt& round );

        // ---- Compaction (Specifications/Agents/Compaction.md) --------------------------------

        /// One response's compaction: what it answers, what stops it, and whether it has failed once already.
        struct CompactionRun
        {
            const Conversation::Content& message;

            /// What the program said before the message; the two stay together, and as they stand.
            std::string_view said;

            std::stop_token stop;
            Response& response;
            bool gave_up{ false };
        };

        /// The prompt length that sets compaction off here. A summary always has its room below the limit.
        [[nodiscard]] dim_t compactionTrigger( const CompactionPolicy& policy ) const;

        [[nodiscard]] bool compactionIsDue( const std::vector<std::int32_t>& tokens, const CompactionRun& run ) const;

        [[nodiscard]] bool messageFitsAlone( const CompactionRun& run ) const;

        /// @return True when the conversation changed. Whatever else happened, this response tries no more.
        template<typename TEmit>
        bool compactNow( CompactionRun& run, const TEmit& emit );

        /// Whether the turn holds a summary an earlier compaction left: the model's own turn, or the user turn a conversation
        /// stored before 2026-12-30 holds it in.
        [[nodiscard]] static bool isSummaryTurn( const Conversation::Turn& turn ) noexcept;

        /// How many turns at the front a compaction left and nothing has answered since: the summary, the pictures carried
        /// after it and the program's words. Zero for a conversation that begins with none.
        [[nodiscard]] static std::size_t compactedHead( std::span<const Conversation::Turn> turns ) noexcept;

        /// Add what a program says and the message it says it before, each a turn of its own; an empty one adds none.
        static void addMessage( std::vector<Conversation::Turn>& turns, std::string_view said, const Conversation::Content& message );

        /// How many turns at the conversation's end are the message not yet answered, with what the program said before it.
        [[nodiscard]] std::size_t unansweredTurns( const CompactionRun& run ) const;

        /// Where the turn in progress begins: the message not yet answered, or the latest reply with calls and its
        /// results. Those stay as they stand.
        [[nodiscard]] std::size_t turnInProgress( std::size_t unanswered ) const;

        /// The prompt options a summary is written under: the session's, with the policy's variables over them.
        [[nodiscard]] Conversation::PromptOptions summaryOptions( const CompactionPolicy& policy ) const;

        /// Drop the oldest reply with its results, or the oldest turn; an earlier summary goes last.
        static void dropOldestTurns( std::vector<Conversation::Turn>& turns );

        /**
         * @brief Cut the one turn left so a summary can read its beginning. A reply that ran to the context limit would
         *        otherwise leave nothing a summary could read, and the conversation could never go on.
         *
         * @return False when no text of it would be left.
         */
        [[nodiscard]] bool cutToLeaveRoom( Conversation::Turn& turn, dim_t tokens_over ) const;

        /// @param text Holds something other than space.
        [[nodiscard]] static std::string_view withoutOuterSpace( std::string_view text ) noexcept;

        /**
         * @brief Ask the model for the summary. Generates in place of a round, reporting nothing of it.
         *
         * @param earlier The turn holding the summary before this one, if any. A summary it already holds says nothing of
         *        what came since, and accepting it would lose that without a word.
         *
         * @return The summary, or nothing with failure set to why, and worth_another_try when a second attempt may differ.
         */
        [[nodiscard]] std::optional<std::string> writeSummary( const CompactionPolicy& policy,
            const Conversation::Prompt& prompt, const std::vector<std::int32_t>& tokens,
            const std::map<std::string, std::string>& variables, std::string_view earlier, std::stop_token stop,
            std::string& failure, bool& worth_another_try );

        template<typename TEmit>
        CompactionOutcome compactConversation( const CompactionRun* run, const TEmit& emit, std::stop_token stop );

        /// Anything but the message pending and an earlier summary.
        [[nodiscard]] bool hasTurnsToDrop( const CompactionRun& run ) const;

        /**
         * @brief The last resort before a response, when no summary could be written and the message does not fit:
         *        drop the oldest turns unread, so a session that cannot summarize is not refused for good.
         *
         * Goes below the trigger and not just below the limit, so the next message does not pay for another failed
         * summary. The oldest go first and an earlier summary stays, and the conversation's first turn tells the model
         * that something is gone. The message pending is the conversation's last turn.
         */
        template<typename TEmit>
        void dropOldestUnread( const CompactionRun& run, const TEmit& emit );

        /// A prompt that leaves the model no position to answer in is not generated from.
        bool fitsContext( const std::vector<std::int32_t>& tokens ) const noexcept;

        template<typename TEmit>
        static void forwardReplyEvent( const Conversation::ReplyEvent& event, Response& response, const TEmit& emit );

        /**
         * @brief Pass a call through the gate, and put its result in the conversation.
         *
         * Models call tools they invent -- Llama 3.1 8B asked for `get_capital` when offered only `get_weather` --
         * and leave out arguments a tool requires: the gate answers both without asking (ToolGate).
         *
         * The time the person takes to answer is not the response's: the clock is paused while they are asked.
         *
         * @return False when the response was stopped, or ran out of time, before the call ran or while it ran: its
         *         result says so, nothing reports it, and the response ends.
         */
        template<typename TEmit>
        bool answerCall( const Conversation::ToolCall& call, const TEmit& emit, std::stop_token halted, ResponseClock& clock,
            CompactionRun& compaction );

        /// A call of the last round a response may run, which is answered without running it.
        template<typename TEmit>
        void answerNotRun( const Conversation::ToolCall& call, const TEmit& emit );

        /**
         * @brief Answer a call the model wrote that does not parse, so the next round can make it again
         *        (`ToolCalling.md` 4). Nothing runs, and no ToolCalled is reported: the span was reported as written.
         *        The result says why the span could not be read where the template's grammar can tell.
         */
        void answerUnreadable( std::string_view span );

        /// Cut a result to the most tokens its tool may give the model, and tell the model so.
        void cutToResultTokens( ToolOutcome& outcome );

        /// The positions a result's text and its pictures take.
        dim_t resultTokens( const Conversation::Content& result );

        /**
         * @brief A result cut to its first `kept` tokens: its text first, and then whole pictures from the last, since half
         *        a picture is none (Messages.md 6). The model is told what was left out.
         *
         * @param why Ends the sentence that says the text was cut.
         */
        Conversation::Content cutResult( const Conversation::Content& result, dim_t kept, std::string_view why );

        static std::string_view stoppedResult( const ResponseClock& clock, bool while_running ) noexcept;

        /**
         * @brief Put a call's result in the conversation, cut to the context left, and report it.
         *
         * A result that leaves the reply less than its room (replyRoom) first has the conversation compacted around it,
         * under a policy. If it still leaves too little it is cut to its first tokens that leave the room, and the model
         * told it was cut and by how much; one with no room at all is refused, and the model told so. Never left to fill
         * the next prompt, which would end the response with no word of why, or with a word or two of reply.
         */
        template<typename TEmit>
        void addResult( const Conversation::ToolCall& call, ToolOutcome outcome, const TEmit& emit, CompactionRun& compaction );

        /**
         * @brief The positions a prompt that holds a tool result leaves for the reply to it.
         *
         * Under a compaction policy, the summary's: the program's own measure of what a model needs to write something
         * whole, and the room the trigger keeps below the limit anyway. With no policy the program named no room, and
         * one position is left, as before there was one.
         */
        [[nodiscard]] dim_t replyRoom() const noexcept;

        /// The room a call's result has before it runs: what the next prompt leaves once the reply has replyRoom.
        [[nodiscard]] ResultRoom roomForResult( const Conversation::ToolCall& call );

        /// How many tokens the prompt must lose to leave the reply its room.
        dim_t tokensOverReplyRoom( const std::vector<std::int32_t>& tokens ) const noexcept;

        /// A cut between tokens can split a character; its leading bytes alone are not text a template can write.
        static void dropIncompleteLastCharacter( std::string& text );

        /// The model, and its turns on it: this agent's alone, First, unless made over a shared one.
        std::unique_ptr<SharedModel::Seat> seat_;
        Session session_;
        std::vector<std::string> dropped_template_variables_;

        // While a round's calls are answered: its prompt and its reply as generated, which the results continue.
        std::optional<RoundPrompt> continued_;

        // sharedPrefix()'s prompt, and the framing it was rendered with.
        std::string shared_prefix_framing_;
        std::vector<std::int32_t> shared_prefix_tokens_;

        std::vector<std::pair<Conversation::ImageContent, PreparedImage>> prepared_images_;
    };

    /// The agent every published model runs as: CUDA, computing in BF16 whatever its weights' format.
}
