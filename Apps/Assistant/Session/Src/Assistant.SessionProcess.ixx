/**
 * @file Assistant.SessionProcess.ixx
 * @brief Mila Assistant's session process: an agent and its session, spoken to as JSON lines on stdio
 *        (MilaAssistant.md 6.1).
 */

export module Assistant.SessionProcess;

import std;
import nlohmann.json;
import Assistant.CommandTool;
import Assistant.ConversationStore;
import Assistant.Journal;
import Assistant.PersonRecord;
import Assistant.ProjectExplorer;
import Assistant.ProgramRunner;
import Assistant.ProgramResults;
import Assistant.ProgramTool;
import Assistant.WindowRuns;
import Assistant.GitStatus;
import Assistant.RecordMaker;
import Assistant.DataTools;
import Assistant.AppChanges;
import Assistant.ChangeRecorder;
import Assistant.ProjectPlan;
import Assistant.ProjectStore;
import Assistant.WorkspaceFolder;
import Assistant.ExposureRecord;
import Assistant.MemoryHolder;
import Assistant.MilaLicense;
import Assistant.Models;
import Assistant.Places;
import Assistant.PromptFile;
import Assistant.ProgramSetup;
import Assistant.PromptTool;
import Assistant.ResidentAgent;
import Assistant.RoundRecord;
import Assistant.AttachedPictures;
import Assistant.ChatPictures;
import Assistant.RoundTimer;
import Assistant.SearchKeyFile;
import Assistant.SearchKeyStore;
import Assistant.Settings;
import Assistant.SettingsFile;
import Assistant.SetupSteps;
import Assistant.TaskPlan;
import Assistant.SearchedFrom;
import Assistant.WebSearch;
import Assistant.WorkspaceSearch;
import Assistant.WorkspaceTools;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::dim_t;
    using Mila::Dnn::GenerateStatus;
    using Mila::Dnn::WeightQuantization;
    using Mila::Dnn::Compute::DeviceOutOfMemoryError;
    using Mila::Dnn::Conversation::Role;
    using Mila::Dnn::Conversation::ToolCall;
    using Mila::Dnn::Conversation::Turn;
    using Mila::Deployment::ChosenDeployment;
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;

    /**
     * @brief Requests on their way from the reading thread to the session's.
     *
     * Closing it ends the session: pop() then returns nothing, and whatever was still waiting is dropped.
     */
    class RequestQueue
    {
    public:

        void push( nlohmann::json request )
        {
            {
                std::lock_guard<std::mutex> lock( mutex_ );
                requests_.push_back( std::move( request ) );
            }

            ready_.notify_one();
        }

        void close()
        {
            {
                std::lock_guard<std::mutex> lock( mutex_ );
                closed_ = true;
            }

            ready_.notify_one();
        }

        std::optional<nlohmann::json> pop()
        {
            std::unique_lock<std::mutex> lock( mutex_ );
            ready_.wait( lock, [this] { return closed_ || !requests_.empty(); } );

            if ( closed_ )
            {
                return std::nullopt;
            }

            nlohmann::json request = std::move( requests_.front() );
            requests_.pop_front();

            return request;
        }

    private:

        std::mutex mutex_;
        std::condition_variable ready_;
        std::deque<nlohmann::json> requests_;
        bool closed_{ false };
    };

    /**
     * @brief Mila Assistant's session: section 4.2's requests in, section 4.1's events out.
     *
     * One agent at a time over one session, which holds the chat's prompt, tools, rules, grant and limits and
     * the conversation, and keeps them when the model changes. Two threads: the one that called run() does every
     * piece of session work, model loads included, and a second reads requests, so a stop or a tool decision is
     * heard while a reply is being written. Every event is one line on the protocol stream, written under a lock
     * because both threads write.
     */
    export class SessionProcess final
    {
    public:

        /**
         * @param settings The settings as read and overridden by the command line; written back to @p settings_file
         *                 as each one changes.
         * @param problems What could not be read from the settings file, said once the session starts.
         * @param license The licence the package carries, or why it could not be read. Until the person accepts this
         *                text the session installs, loads and answers nothing (AssistantOnboarding.md 4.1).
         * @param projects_folder Where new projects are made; unset, the documents folder's `Mila`
         *                        (proposedProjectsFolder), looked up when a project is made.
         * @param prompt_directory Holds `general.json`, every chat's prompt and tools (AssistantInterface.md 5.5).
         */
        SessionProcess( Settings settings, SettingsFile settings_file, std::vector<std::string> problems,
            std::expected<MilaLicense, std::string> license, Mila::Deployment::AllowedDevices devices,
            std::filesystem::path workspace_directory, std::optional<std::filesystem::path> projects_folder,
            std::filesystem::path prompt_directory, std::ostream& protocol_out );

        /**
         * @brief Open the model the settings name, then answer requests until @p requests ends.
         *
         * @return The process's exit code.
         */
        int run( std::istream& requests );

    private:

        static constexpr std::string_view kStreamId = "stream-1";

        /// The call a chat's name is stored and shown as, never a tool the model is offered (AssistantInterface.md 4.7).
        static constexpr std::string_view kNameChatName = "name_chat";

        /// Requests the session's own threads put on its queue, which the reading thread never accepts from the page.
        static constexpr std::string_view kInternalPrefix = "internal.";
        static constexpr std::string_view kOnboardingListed = "internal.onboarding_listed";
        static constexpr std::string_view kOnboardingInstalled = "internal.onboarding_installed";
        static constexpr std::string_view kProgramClosed = "internal.program_closed";

        /// The person made a folder or renamed something in the Project Explorer, which the reading thread did.
        static constexpr std::string_view kFileChanged = "internal.file_changed";

        /// The setup's chat's title, which it keeps once the setup has ended it (AssistantOnboarding.md 4.4).
        static constexpr std::string_view kSetupChatTitle = "Greetings";

        /// A chat's title until Mila or the person names it (MilaAssistant.md 6.3).
        static constexpr std::string_view kUnnamedChatTitle = "New chat";

        /// The title a conversation has until it is named, in a project or none (2026-12-13: a chat is a chat,
        /// wherever it is); the page shows a chat stored as a project's *New session* as this one.
        [[nodiscard]] static std::string unnamedTitle( std::string_view )
        {
            return std::string( kUnnamedChatTitle );
        }

        /// The interview's prompt, and Mila's opening words in its first chat, both in the prompts folder.
        static constexpr std::string_view kInterviewPrompt = "interview.json";
        static constexpr std::string_view kInterviewOpening = "interview-opening.txt";

        /// What is new in this version, written at release time for the person, in the prompts folder; none when a
        /// release has nothing to tell (AssistantOnboarding.md 4.3, round 9).
        static constexpr std::string_view kWhatsNew = "whats-new.txt";

        /// What a request the licence holds back is told; the page asks for the licence before it sends one.
        static constexpr std::string_view kLicenseFirst = "Accept Mila's License first. It is shown when Mila starts.";

        /// What the session's thread is doing, for an error to say where it happened.
        enum class Work
        {
            None,
            Turn,
            Load,
            Install,
            Settings,
        };

        /// A call waiting on the person, answered from the reading thread.
        struct Approval
        {
            std::string turn_id;
            std::string call_id;
            std::promise<ToolAnswer> answer;

            /// False for a call asked every time, which an answer for the conversation does not settle.
            bool conversation_offered{ true };

            /// True for request_folder, whose allowing answer must carry the folder the person chose.
            bool folder_asked{ false };

            /// For open_place in a chat that has read from outside: the places the person chooses among, whose
            /// allowing answer must name one.
            nlohmann::json places;
        };

        using Handler = std::function<Mila::Agents::ToolResult( const std::string& arguments, const Mila::Agents::ToolGrant& grant, std::stop_token stop )>;

        /// The code that runs a tool, what it touches and where its result comes from.
        struct RegisteredTool
        {
            Mila::Agents::ToolNeeds needs;
            Handler run;
            Mila::Agents::ResultOrigin origin{ Mila::Agents::ResultOrigin::Outside };
        };

        Mila::Agents::Session& session() noexcept;

        const Mila::Agents::Session& session() const noexcept;

        // ---- The reading thread -----------------------------------------------------------

        /**
         * @brief Read one request per line until the input ends, which ends the session.
         *
         * A stop and a tool decision are acted on here, because the session's thread is inside the reply they are
         * about. A second turn while one is running is refused here, so that the refusal does not wait for it.
         */
        void readRequests( std::istream& requests );

        void stopReply();

        void decideToolCall( const nlohmann::json& request );

        // ---- The session's thread ---------------------------------------------------------

        void handle( const nlohmann::json& request );

        // ---- A turn -----------------------------------------------------------------------

        void respond( const nlohmann::json& request );

        /**
         * @brief A program with a window that a chat's run_program opened has closed: Mila replies on its own with how
         *        it ended, while that chat is the one in use and nothing else runs. Otherwise the
         *        chat's next message carries it, since every turn places program_result for an ending not yet read.
         */
        void programClosed( const nlohmann::json& request );

        void onAgentEvent( const AgentEvent& event, RoundTimer& timer, const std::stop_token& stop );

        /// A compaction's step in the turn, for the page to show in its place: began, compacted or failed.
        void sendCompaction( std::string_view phase, const AgentEvent& event );

        void sendText( std::string_view channel, std::string_view text );

        /// A round's measurements, and its reasoning and text for the turn as stored.
        void endRound( const RoundTimer& timer, const AgentEvent& event, const std::stop_token& stop );

        /// How the person is asked: the call is shown, and the reply waits for their answer from the reading thread.
        ToolAnswer askAboutCall( const Mila::Agents::ToolQuestion& question );

        /// The person allowed a change: the chat's grant now holds its folder to read and write. The app widens it, on
        /// the person's answer; the gate gives the call the grant as it stands once the answer is in.
        void allowChangesInFolder();

        /**
         * @brief What the call would reach if allowed, from its grant as the gate narrowed it to the tool: each
         *        folder and its access, the program folders, and whether the network -- for a command, only when
         *        the call asks for it, as it runs.
         */
        static nlohmann::json reaches( const Mila::Agents::ToolQuestion& question );

        /// In a chat that has read from outside, what it read, the newest first and at most three, for the question's
        /// *This chat has read* (AssistantInterface.md 5.6); null in a chat that has not.
        nlohmann::json hasRead( const Mila::Agents::ToolQuestion& question ) const;

        /// One thing from outside a chat has read or been given, in the person's words.
        std::string sourceWords( const Mila::Agents::ExposureSource& source ) const;

        /// The latest things from outside the open chat has, three at most; none for a chat with none.
        std::vector<std::string> outsideWords() const;

        /**
         * @brief In a chat that has read from outside, the address or search words a call sends when the person's own
         *        messages never wrote them, compared literally; null otherwise (AssistantInterface.md 5.6).
         */
        nlohmann::json notInPersonsWords( const Mila::Agents::ToolQuestion& question ) const;

        /// Whether words that are not the person's own are in something they pasted, so the question can say so.
        bool inWhatWasBrought( const nlohmann::json& words ) const;

        void callAnswered( const ToolCall& call, std::string_view result, bool is_error, bool exposes );

        /// Announce a call to the page and store it; @p summary, when given, is its line in place of its tool's summary.
        std::string announceCall( std::string_view name, std::string_view arguments, std::string_view summary = {} );

        /// A call the model wrote that the template could not read, shown as a failed try of the tool it names.
        void unreadableCall( std::string_view span );

        /// The stored record of a call this turn announced.
        nlohmann::json& storedCall( const std::string& call_id );

        /**
         * @brief How the turn ended, from its last round.
         *
         * A reply stopped while a call waited ends on a round that finished its call, so the stop is what says it
         * was cancelled. A turn with no round had no room in the context to start one.
         */
        std::string_view turnFinish() const;

        /// The reply joins the stored conversation, after the message stored on send, as the page shows it and as
        /// the model read it.
        void recordTurn();

        // ---- Conversations ----------------------------------------------------------------

        /// Store the conversation as it stands; `sent` is a message the agent has not taken in yet, stored after it.
        void saveConversation( const Turn* sent = nullptr );

        void startNewConversation();

        /// The session's conversation no longer belongs to a stored one; the next turn starts one.
        void forgetConversation();

        /// The chat under way ends, kept as it stands, and the next message begins another (AssistantMasterSession.md 5).
        void endChat();

        /**
         * @brief A full context: the chat under way ends as at its end, and a new chat goes on from the compacted
         *        conversation, which carries the old one's summary, under the same name (AssistantMasterSession.md 5). The
         *        model reads nothing again; the window shows the chat going on.
         */
        void rollOverChat();

        /**
         * @brief A message written in another context than the chat's: the chat under way ends as it stands, and a new
         *        chat begins in @p context, unnamed, the model's conversation going on so nothing is read again. Its project summaries are not asked for here, so the reply does not wait on them; the caller
         *        names it with startUnnamed once the focus is in use.
         */
        void beginChatIn( const std::string& context );

        /**
         * @brief Each project session of the chat under way that has no summary is given Mila's, asked in a question aside
         *        while the chat is still in the model's cache (AssistantMasterSession.md 4.3; AssistantProjects.md 7.2).
         *        A session whose summary could not be had keeps what its records prove.
         */
        void summarizeProjectSessions();

        /**
         * @brief The project's note written again by Mila, asked aside as the session's summary is, after a chat whose
         *        work changed the project, so its note never tells of work as still to do once it is done
         *        (2026-12-16: the Ants note still said to make the app the chat had made). It is written from the notes this
         *        chat may be given and admitted as note_understanding admits one (AssistantWhatTheModelIsTold.md 5.1).
         */
        void renewProjectNote( const std::string& project_id, const std::string& name, bool exposed );

        /**
         * @brief Turn the conversation to the project @p project_id, or to the Workspace for an empty id or one that names
         *        no project: its folder at the project's access, and the tools that work in a project, from the next
         *        round. The conversation itself never changes (AssistantMasterSession.md 4.2).
         */
        void useFocus( const std::string& project_id );

        /// where_and_when's work: the date, time and time zone on this computer now, and the project the person is in,
        /// with their own words about it, or the Workspace.
        std::string whereAndWhen() const;

        /**
         * @brief What the app says before the person's next message, in its own name: the day, and where the person is, each
         *        only when the model has not been told it as it is now (AssistantWhatTheModelIsTold.md 4), and what the person
         *        did in the window since (7). Empty when nothing changed.
         */
        std::string appSays();

        /// The programs with a window this chat ran that ended and that the model has not been told of, each as the app's own
        /// line, by path (AssistantWindowPrograms.md 3).
        std::vector<std::pair<std::string, std::string>> endingsToTell() const;

        /// Has the day and the place said again with the next message: the model's conversation is a new one, one opened
        /// again, or one that does not hold what was last said.
        void forgetWhatWasSaid();

        /// Has what was said before a message that never joined the conversation said again with the next.
        void forgetWhatDidNotJoin();

        /// What the person did in the project @p project_id, or to what Mila remembers for an empty id, since the model was
        /// last told; nothing where this conversation has not been. The journal counts as told from here.
        std::string newActions( const std::string& project_id );

        /// A link the person opened from this chat, kept with it for Activity (AssistantInterface.md 5.7).
        void recordLinkOpened( const std::string& url );

        /// `creation.loaded` for a file a chat wrote (`conversation_id`, `path`): where it came from, its text where the
        /// page can show it, and how it compares with the disk.
        void openCreation( const nlohmann::json& request );

        /// The person took back something Mila could reach (AssistantInterface.md 4.12): a chat's folder, or what they
        /// allowed for the open chat. A request waits for any reply being written, so it applies from the next.
        void removeReach( const nlohmann::json& request );

        /// The stored chat @p id made the one the session holds, the active chat.
        void openConversation( const std::string& id );

        /// The stored chat @p id sent to the window to be viewed, on the request reader while a reply is under way; the
        /// session keeps the chat it holds (AssistantInterface.md 4.7).
        void viewConversation( const std::string& id );

        void renameConversation( const std::string& id, std::string title );

        void deleteConversation( const std::string& id );

        /// Removes a project's or loose chat's commands' home, with the caches in it; an id this store did not give names none.
        void removeCommandsHome( const std::string& id ) const;

        bool conversationHasUserTurn() const;

        // ---- Projects (AssistantInterface.md phase 4) ---------------------------------------

        /// A new chat, in the project the request names when it names one that is stored.
        void newConversation( const nlohmann::json& request );

        /// `project.new`: a name, a purpose that may be empty, and chats to move in.
        void newProject( const nlohmann::json& request );

        /// `project.update`: one change of a project's name, purpose, instructions or folders.
        void updateProject( const nlohmann::json& request );

        /// `project.delete`: the project, its history and its record go; its chats are kept in no project or deleted,
        /// as the request says. No folder of the person's is touched.
        void deleteProject( const nlohmann::json& request );

        /**
         * @brief Make a chat's folder the root of a project stored before it had one: the folder a piece of work was
         *        begun in is where the project's later chats start. A project with a root gains no
         *        other folder this way.
         *
         * @param making The folder joins as the project is made from Mila's suggestion, which leaves it undoable.
         * @param access Read and change for a folder given to the project's chat, which is the person's own choice in
         *        the picker; a chat's folder that joins keeps the access the chat held it with.
         * @return Whether the folder joined.
         */
        bool adoptFolder( const std::string& project_id, const std::string& folder, const std::string& conversation, bool making,
            Mila::Agents::FolderAccess access );

        /// The open chat holds its project's root as the record now has it, at its access, offered its file tools from
        /// the next round; a project with no root leaves the chat as it is.
        void holdProjectRoot( const nlohmann::json& project );

        /**
         * @brief A new project's record, stored, and its event; @p suggested names the chat and call it was offered on,
         *        or is null.
         *
         * @param root The folder it is made with, in UTF-8; empty for one Mila makes in the person's documents folder,
         *        named for the project and held at Read and change (AssistantProjects.md 2.1).
         * @param access The access a given root is held at: Read and change for one the person chose, a chat's own for
         *        the folder of the chat it is made from.
         * @param with_folder False for a project of sessions alone: its folder is made, but its sessions do not work in
         *        it until one asks for a folder (AssistantProjects.md 10.1); a root given is kept either way.
         * @return Its id.
         * @throws std::runtime_error when its folder cannot be made, or the one given is not a folder.
         */
        std::string makeProject( const std::string& name, const std::string& purpose, const nlohmann::json& suggested,
            const std::string& root, Mila::Agents::FolderAccess access = Mila::Agents::FolderAccess::ReadWrite,
            bool with_folder = true );

        /**
         * @brief The folder new projects are made in: the one the command line named, else the documents folder's `Mila`.
         *
         * @throws std::runtime_error when none was named and the platform names no documents folder.
         */
        std::filesystem::path newProjectsFolder() const;

        // ---- Projects Mila makes and moves (AssistantInterface.md 5.3, 5.4 and 6) -------------

        /// make_project's work, once the person agreed in words (on its card, in a chat that has read from outside): the
        /// project made in its folder, this chat and the earlier chats named moved in, the record kept on its call and
        /// shown, and what the model is told.
        std::string makeSuggestedProject( const std::string& arguments );

        /// The chat given Mila's name for it, numbered when another chat has the name, and the list told (4.7).
        void nameChat( const std::string& given );

        /**
         * @brief The model's name for a chat that has none, from what the person wrote in it, asked in a prompt of its
         *        own: no tools, no thinking and none of the conversation, since a model asked within the conversation
         *        called one of its tools instead (Agents/QuestionAside.md).
         *
         * @return The name, empty when nothing written yet says what the chat is about, or why there is none.
         */
        std::expected<std::string, std::string> askForChatName( std::stop_token stop );

        /**
         * @brief One question asked after the conversation, as its next prompt, that never joins it
         *        (Agents/QuestionAside.md): the model's reply as the template's reader read it, or why there is none.
         */
        std::expected<Mila::Dnn::Conversation::Reply, std::string> askAside( std::string_view question, int reply_tokens,
            std::stop_token stop );

        /// The reply to a prompt that never joins the conversation, which is set aside in the model for it and put back,
        /// so the next message reads only itself.
        std::expected<Mila::Dnn::Conversation::Reply, std::string> generateAside( const Mila::Dnn::Conversation::Prompt& prompt,
            int reply_tokens, std::stop_token stop );

        /// The chat named as its reply ends, while it has no name, shown as a name_chat call of that reply.
        void nameUnnamedChat( std::stop_token stop );

        /// A new chat is *New chat*, in a project or none, until Mila or the person names it.
        void startUnnamed();

        /// change_project's work: the project the words name renamed, its purpose written, or placed within another or the
        /// Workspace, each change in its journal as Mila's; its instructions only suggested.
        std::string changeProjectByMila( const std::string& arguments );

        /// change_project's instructions, kept as a suggestion that waits for the person; what the model is told of it.
        std::string suggestInstructions( const nlohmann::json& project, const std::string& instructions );

        /**
         * @brief Take away the project's waiting suggestion, and set @p state on the call that made it, where its chat is stored.
         *
         * @return The suggestion, or null when none waited.
         * @throws std::runtime_error when it cannot be removed or its chat cannot be stored.
         */
        nlohmann::json settleSuggestion( const std::string& project_id, std::string_view state );

        /// `instructions.decide`: the person uses or declines the instructions waiting on a project.
        void decideInstructions( const nlohmann::json& request );

        /// Instructions stored before Mila's waited, and that the journal does not show to be the person's, wait for them now.
        /// Nothing is left to do once done, since only the person's answer writes instructions.
        void sortEarlierInstructions();

        /// rename_chat's work: a chat the words name, or this one, given a new name.
        std::string renameChatByMila( const std::string& arguments );

        /// delete_from_workspace's work, once the person said yes on its card: a project, its chats kept in no project,
        /// or a chat other than this one.
        std::string deleteByMila( const std::string& arguments );

        /// The record of what the call being run did, kept on its call and shown in the chat.
        void keepOffer( nlohmann::json offer );

        /// The record kept on @p call_id in a stored chat, changed by @p change and stored again, the chat read fresh so a
        /// move @p change made is kept.
        void changeStoredOffer( const std::string& conversation_id, const std::string& call_id,
            const std::function<void( nlohmann::json& )>& change );

        /// `project.undo`: a project made from a suggestion, while nothing has changed it, goes, and its chats return to
        /// no project; its folders are never touched.
        void undoProject( const nlohmann::json& request );

        /// Whether a stored project can still be undone (Assistant.Offers' projectUndoable).
        bool undoable( const nlohmann::json& project, const std::vector<nlohmann::json>& projects ) const;

        // ---- What Mila understands (AssistantInterface.md 4.5, 5.6 and phase 7) -------------

        /**
         * @brief note_understanding's work: the note written into the chat's project, clean or, from a chat that has read from
         *        outside, marked; and what the model is told.
         *
         * It rests on this chat and on whatever the notes this chat was given rested on.
         */
        std::string noteUnderstanding( const std::string& arguments );

        /**
         * @brief read_project_notes' work, and read_marked_notes' when @p marked: one of the project's notes as data. The clean
         *        one exposes nothing; the marked one is from outside, so the gate exposes the chat before the model reads it.
         */
        Mila::Agents::ToolResult readProjectNotes( bool marked );

        /**
         * @brief A data tool's work for the model, over the records of this chat's project (AssistantProjectApps.md 5):
         *        the records as data, from outside as a file's contents are; a call that cannot be answered says why in
         *        Mila's words.
         */
        Mila::Agents::ToolResult answerDataTool( std::string_view tool, const std::string& arguments ) const;

        /// read_app's work: the app in this chat's project's `App/`, and the kit it is written with the first time this
        /// conversation reads it, as data.
        Mila::Agents::ToolResult readApp();

        /**
         * @brief write_app's work: a new version of this chat's project's app, checked by the window and kept only when
         *        it loaded, then shown and put in the project's journal as `app.changed`, resting on this chat.
         *
         * @throws std::exception with words for the model when nothing was changed -- a wrong use, a version the check
         *         refused, no kit from the window -- so the call fails as the model reads it.
         */
        Mila::Agents::ToolResult changeApp( const std::string& arguments, std::stop_token stop );

        /// Whether this chat's project has any records.
        bool hasRecords() const;

        /// Whether the turn's last call of the model's own work, past the plan's, failed.
        bool lastWorkFailed() const;

        /// `project.update` with `understanding`: the person's edit of the note @p note_id, clean or marked, or null to clear it.
        void changeUnderstanding( const std::string& project_id, const std::string& note_id, const nlohmann::json& value );

        // ---- The project's plan (AssistantMasterSession.md 4.4) -----------------------------

        /// Takes up the plan of the project in focus as its file holds it now, or none.
        void loadPlan();

        /**
         * @brief The project's plan becomes @p changed, last worked on by this chat: written first, then taken up and shown.
         *
         * @throws std::runtime_error, std::invalid_argument when it cannot be kept; the plan is then as it was.
         */
        void keepPlan( ProjectPlan changed );

        /// make_plan's work. A project has one plan, so one with steps left is ended by change_plan first.
        std::string makePlan( const std::string& arguments );

        /**
         * @brief update_step's and change_plan's work: the plan in focus changed by @p change, which gives what the model is
         *        told.
         *
         * @param writes_words Whether the change writes steps, whose words then carry what this chat has read.
         */
        std::string changePlan( const std::function<std::string( TaskPlan& )>& change, bool writes_words );

        /// read_plan's work: the plan as it stands, from outside when a chat that had read from outside wrote it, or when
        /// Mila did not make it in this project, as with a folder that came with a `.mila` of its own.
        Mila::Agents::ToolResult readPlan();

        /// Whether this chat is the last that worked on the plan, so what it does is the plan's work.
        bool worksOnPlan() const;

        /// A reply that failed leaves its step failed, not under way.
        void failOpenStep();

        /// A deleted chat takes every project's note that rests on it (AssistantInterface.md 8, *Deleting*).
        void clearNotesFrom( const std::string& conversation_id );

        /// The system prompt for the tools offered; it says nothing of the project in focus, which the app tells (appSays).
        std::string systemPrompt( const std::set<std::string, std::less<>>& offered ) const;

        /// The stored project, or nothing for an empty id or one that names none.
        std::optional<nlohmann::json> projectOf( const std::string& id ) const;

        /**
         * @brief The folder every chat in this project holds: the project's root, at the project's access
         *        (AssistantProjects.md 2.1).
         *
         * @return The folder in UTF-8 and its access, or nothing for a project stored before it had a root, or one of
         *         sessions alone whose folder its sessions do not work in yet (10.1): their sessions ask with
         *         request_folder.
         */
        static std::optional<std::pair<std::string, Mila::Agents::FolderAccess>> startingFolder( const nlohmann::json& project );

        /// The project's folder whether or not its sessions work in it, in UTF-8; empty for a project stored without one.
        static std::string madeOrHeldFolder( const nlohmann::json& project );

        /// The access the project holds a folder at, or nothing when the folder is not the project's root.
        static std::optional<Mila::Agents::FolderAccess> projectAccess( const nlohmann::json& project, std::string_view folder );

        /// An event, by the person unless it says otherwise, as an app's fact in the journal's envelope: in the
        /// journal of each stored project it names, as `project` or `from`, else in the workspace's activity.
        void recordEvent( nlohmann::json event );

        /**
         * @brief Bring every journal to the envelope, and start each project's from its record where it does not rebuild
         *        it (AssistantWorkspaceNodes.md 3, 4). Done once, as the session starts.
         */
        void alignJournals();

        /**
         * @brief Place a stored project within another, or in the Workspace when @p within is empty, recording a
         *        `project.placed` entry with what changed. The placement must already be allowed (placementProblem).
         */
        void placeProject( nlohmann::json project, const std::string& within, nlohmann::json details );

        /// Move the projects held by @p id to where it is, before it goes, so deleting a project deletes none it holds.
        void releaseHeldProjects( const std::string& id );

        /// Forget a deleted project or chat in every event that names it (AssistantInterface.md 8, *Deleting*).
        void forgetEverywhere( const std::string& id );

        // ---- The chat and its tools --------------------------------------------------------

        /**
         * @brief Give the session a chat's system prompt, tools, limits, rules and grant (AssistantInterface.md 5.5).
         *
         * Every chat is offered every tool whose work can be done here, under one prompt. Its grant holds the network,
         * for reading pages and searching, and the folder given, if any, to read; the person can give it one later
         * through request_folder, and allows changes there when a call first makes one. Its reply is bounded by the
         * context and the person's Stop. Plan updates run without asking; every other call is asked about, and one that
         * uses the network every time.
         *
         * @param folder The folder the chat was stored with, in UTF-8, or empty. One that cannot be granted -- gone, or
         *               on a computer whose grant holds no folder yet -- is said, and the chat opens without it.
         * @param access How far the chat starts in it: read, unless the folder is its project's and the person chose
         *               *Read and change* there (AssistantInterface.md 10).
         * @param from_project True for a folder the chat holds because its project does, which goes from the chat when
         *                     the project lets it go.
         */
        void useChat( const std::string& folder, Mila::Agents::FolderAccess access = Mila::Agents::FolderAccess::Read,
            bool from_project = false );

        /**
         * @brief The chat's grant, from its folder and whether commands are on: the network, the folder at the access the
         *        person has given, and, once it may be changed and the container is open, what commands run with.
         *
         * Commands get the network only by asking, call by call (ContainedPrograms.md decision 11): the grant holds it and
         * run_command narrows it away from every other call.
         *
         * @throws std::invalid_argument for a folder the grant refuses; the grant is unchanged then.
         */
        void grantChat();

        /**
         * @brief request_folder's work, once the person has allowed it: the folder they chose joins the chat's grant for
         *        the rest of the chat (AssistantInterface.md 5.5).
         *
         * The grant is the app's to widen and is never widened by a call (ToolCalling.md 3.3): the call only asks, and the
         * person's choice in the picker is what widens it.
         */
        std::string grantChosenFolder();

        /**
         * @brief The sentence that tells the model which tools a folder new to this chat brings, from its next round.
         *
         * Said in the result of the call that gave the folder, the newest thing in the prompt, because a model that noted
         * earlier in the turn that it had no such tools went on from that note (Qwen 3.8 fp4-cb3, Hello World 5,
         * 2026-11-30). Empty when no tool works in a folder.
         */
        std::string folderToolsSentence() const;

        /**
         * @brief open_place's work: the place the person's words name, or the one they chose among several, opened in
         *        the pane by `turn.went`, and what it shows said to the model (AssistantInterface.md 5.2).
         *
         * Several that fit go to the model to ask about; in a chat that has read from outside they went to the person
         * when the call was asked about, and the model is told none of their names.
         */
        std::string openPlace( const std::string& arguments );

        /// The places open_place's words name, from the store as it stands.
        nlohmann::json placesFor( const std::string& arguments ) const;

        /// What of this chat decides what search_workspace and read_found reach.
        SearchedFrom searchedFrom() const;

        /// Run one of the two, and store with its call what a note written later rests on.
        Mila::Agents::ToolResult searchWorkspace( std::string_view tool, const std::string& arguments );

        /// The call's line in the chat: what is looked for, or what is opened by name. Empty for any other tool.
        std::string searchLine( std::string_view tool, std::string_view arguments ) const;

        /// The prompt's passages and its tools, from the next response on; the model and conversation stay.
        void usePrompt( const std::filesystem::path& path );

        /// A key given or removed, or commands turned on or off, changes the open chat's prompt and tools from its next
        /// response.
        void refreshTools();

        /// The code that runs a tool, offered whenever the chat's prompt describes it.
        void registerTool( std::string name, Mila::Agents::ToolNeeds needs, Handler handler,
            Mila::Agents::ResultOrigin origin = Mila::Agents::ResultOrigin::Outside );

        /// A tool Mila::Agents provides, which a prompt names rather than describes.
        void useMiloTool( Mila::Agents::Tool tool );

        /**
         * @brief What a write to a `.gitignore` did to the files Mila wrote in this chat: a sentence naming those now
         *        ignored, which git and the project's history will not keep, appended to the write's result; empty for
         *        any other write or none ignored (AssistantProjects.md 4.2).
         */
        [[nodiscard]] std::string ignoredNote( const std::string& arguments ) const;

        /**
         * @brief Offer exactly the tools the prompt describes and the session can run here, and the system prompt's
         *        passages about them.
         *
         * Describing a tool nothing runs primes the model to call it, so one with no handler is left out, and so is
         * every tool that needs a folder where the grant can hold none (AssistantInterface.md 5.5, *On a Mac*). What the
         * person is looking at never changes the tools or the prompt, so a move between projects reads nothing again
         * (AssistantMasterSession.md 4.1): a call that needs what the focus lacks says so (focusRefusal).
         */
        void offerTools();

        /// Why a call of this tool cannot run where the person is now, said for the model; none when it can.
        std::optional<std::string> focusRefusal( std::string_view name, bool works_in_folder ) const;

        /// offerTools now, or, from inside a call, once its result is in: the gate is running one of the tools it would
        /// replace.
        void offerToolsWhenSafe();

        /// At a turn's end: the tools a call changed, and those kept for the next turn, are offered as they now stand.
        void offerToolsAtTurnEnd();

        // ---- Models -----------------------------------------------------------------------

        /// The request a load sends: these devices, the context fixed or the longest that fits, and a quantization to
        /// apply as the weights load when one is asked for.
        Deployment::Request requestFor( std::optional<WeightQuantization> quantization ) const;

        /// requestFor's request for one installed model, with the KV cache the library chooses for it from the planner's
        /// prices of both formats (Mila::Deployment::chooseDeployment); the uncompressed cache when it cannot be priced.
        /// What each priced at is said as a `log` event. The plan it was chosen on comes with it, for the load to run.
        ChosenDeployment requestForModel( const std::string& name, std::optional<WeightQuantization> quantization );

        /// The model the settings remember, opened once the page's first `ready` is answered; one that will not open is
        /// said in the page's no-model state, where the person chooses another.
        void openRemembered();

        void loadModel( const nlohmann::json& request );

        /**
         * @brief Change model, clearing the conversation, as the person asked: a model's name, checked before the
         *        one resident is released, so a name that will not open leaves it working.
         *
         * A model that does not fit is found only once the card is free; the one it replaced is then loaded again.
         */
        void switchModel( const std::string& name, std::optional<WeightQuantization> quantization );

        /**
         * @brief Open a model on a request, saying how it goes: a load from start to end, and why it failed if it did.
         *
         * @param plan The plan already made for the request with the card as it is now, if one was.
         * @return False, having said why, when nothing could be opened; nothing is resident then, and the session is
         *         held.
         */
        bool open( const std::string& name, std::optional<WeightQuantization> quantization, const Deployment::Request& request,
            const std::optional<Mila::Deployment::Plan>& plan = std::nullopt );

        void installModel( const std::string& name );

        /// The install's bytes so far, said across every file it downloads; false once the person asked it to stop.
        bool installProgress( std::uint64_t received, std::uint64_t total );

        void removeModel( const std::string& name );

        // ---- Onboarding (AssistantOnboarding.md 4.4) ---------------------------------------

        /// Whether the setup is to install the model for this computer and run the interview: begun and not finished, or
        /// never begun by a person with no model remembered.
        bool onboardingDue() const;

        /// Where the onboarding stands, as session.state says it: "due", "started", "done", or null.
        nlohmann::ordered_json onboardingState() const;

        /// Starts the worker that lists the model hub and picks the model for this computer, and, once the
        /// person has agreed, downloads it, so the session answers the person while it runs. Nothing when one is
        /// running.
        void startOnboarding( bool download );

        /// The worker's whole run: what it finds is handed to the session's thread as internal requests.
        void prepareOnboarding( Deployment::Request request, bool download );

        /// onboarding.download: the person agreed on *Getting Mila Ready*; kept, and the download begins.
        void agreeToDownload();

        /// onboarding.panes_done: the person reached the end of the panes, so the interview may open, and this
        /// version's onboarding is gone through.
        void panesDone();

        /// What is new in this version, for an update's onboarding: the text shipped beside the prompts, when the
        /// person last went through an older version's onboarding; empty otherwise.
        std::string whatsNew() const;

        /// On the session's thread: the model hub's list, or why it could not be read.
        void onboardingListed( const nlohmann::json& request );

        /// On the session's thread: the setup's model is on this computer, or why it is not; it is then loaded,
        /// before the terms are accepted, so the first chat waits only on them.
        void onboardingInstalled( const nlohmann::json& request );

        /// The interview's first chat, opened with Mila's opening words once the terms are accepted and the model is
        /// loaded; for a person who stopped part way, the chat it began waits in the Workspace and is not opened.
        void beginInterview();

        /// remember_name: what the person asked to be called, kept in the settings, and the setup's first step done.
        std::string rememberName( const std::string& arguments );

        /// remember_about_user: one statement about the person, said or inferred, kept in the record with this chat as
        /// where it came from (AssistantPersonRecord.md 3).
        std::string rememberAboutUser( const std::string& arguments );

        /// `person.add`: the person's own entry, written in Settings; `person.forget`: an entry deleted.
        void addAboutPerson( const nlohmann::json& request );

        void forgetAboutPerson( const nlohmann::json& request );

        /// The person removes an entry; one of Mila's goes in the journal without its words. @return False when there is none.
        bool forgetRemembered( const std::string& id );

        /// person.keep: an entry that waited is kept, and every later chat is told it (AssistantPersonRecord.md 3.1).
        void keepAboutPerson( const nlohmann::json& request );

        /// skip_question: the name skipped, or the whole setup, which ends it.
        std::string skipQuestion( const std::string& arguments );

        /// Whether the open chat is the setup's, with the setup under way.
        bool inSetup() const;

        /**
         * @brief What a step's tool tells the model once the step is marked: the next question, or, with every step
         *        answered, that the setup has ended, which ends it.
         *
         * @param kept What the tool did, said first.
         */
        std::string afterStep( const SetupSteps& steps, std::string_view kept );

        /// The setup is over: kept in the settings, and the chat it ran in ends once this turn is over.
        void endSetup();

        /**
         * @brief The setup's chat ends after its last reply and is kept as a record under its own name; what the
         *        person writes next starts a new chat (AssistantOnboarding.md 4.4, AssistantProjects.md 7.1).
         */
        void endSetupChat();

        /**
         * @brief Open the resident model again on another request, the conversation kept: a context sizes the
         *        model's buffers as it is built, so a new one is a new agent over the same session.
         *
         * A request that does not fit puts the model back at the context it had.
         */
        void reopen( const Deployment::Request& request, std::string_view done );

        // ---- Settings ---------------------------------------------------------------------

        /// One change per request (MilaAssistant.md 4.2); what the session says about it arrives as its own events.
        void changeSetting( const nlohmann::json& request );

        void changeContext( const nlohmann::json& value );

        void changeThinking( const nlohmann::json& value );

        void changeEffort( const nlohmann::json& value );

        void changeSampling( const nlohmann::json& change );

        static std::string_view samplingBounds( std::string_view key ) noexcept;

        void changeSeed( const nlohmann::json& value );

        /// A key is kept and searching offered from the next response; null or empty removes both.
        void changeSearchKey( const nlohmann::json& value );

        void useSearchKey( const std::string& key );

        void changeRunCommands( const nlohmann::json& value );

        /// `person_name` from Settings: what Mila calls the person, which every chat's prompt carries; empty or null
        /// forgets it.
        void changePerson( const nlohmann::json& request );

        /// `commit_name` or `commit_email` from Settings: what the person's commits carry (MilaAssistant.md 3.7); empty
        /// or null forgets it.
        void changeCommitIdentity( const nlohmann::json& request );

        /// The home commands in the open chat are given, when commands may run there; nothing otherwise.
        std::optional<std::filesystem::path> commandsHome() const;

        /**
         * @brief Opens MXC from the session's own folder and finds the build tools, so a chat with a folder can offer
         *        run_command; what failed is kept for Settings to show.
         */
        void useCommands();

        void useDetail( const std::string& detail );

        // ---- The licence ------------------------------------------------------------------

        /// Whether the person accepted the very text this package carries; a package with another text asks again.
        bool licenseAccepted() const;

        void sendLicense();

        /**
         * @brief The person accepted the licence the page showed them, named by its digest, so an acceptance is
         *        always of the text that was read. Kept for the next launch; the remembered model then opens.
         */
        void acceptLicense( const std::string& sha256 );

        /// Kept for the next launch; a file that cannot be written is said, and the setting still applies now.
        void saveSettings();

        // ---- The template's own variables -------------------------------------------------

        const Mila::Dnn::Conversation::TemplateVariable* templateVariable( std::string_view name ) const;

        /// Whether the resident model reasons, and its template can turn that off.
        bool hasThinkingSwitch() const;

        /// The template's effort variable, where its thinking has levels and is on.
        const Mila::Dnn::Conversation::TemplateVariable* effortVariable() const;

        /**
         * @brief The settings as the resident model's template variables, each only where the template has it.
         *
         * Tools go in the system message where the template can place them there. Llama 3.1's template puts them in
         * the first user message by default, under an instruction to answer with a call, and Llama 3.1 8B then called
         * a tool for every question; with them in the system message and a system prompt saying when to call, it
         * answered 10 of 10 questions that needed none (measured 2026-10-25).
         */
        void applyTemplateVariables();

        // ---- Attachments ------------------------------------------------------------------

        /**
         * @brief Open a picture the page attaches and hold it until its message is sent, or refuse it by name.
         *
         * Runs on the thread of its own that attachments have, so neither a reply nor the person's Stop waits for a large one.
         */
        void addAttachment( const nlohmann::json& request );

        /**
         * @brief What the person sent, each part with where it came from, or why it cannot be sent.
         *
         * `parts` holds texts, each with its `source`, and the pictures' ids. A request without them is typed text.
         */
        std::expected<Mila::Dnn::Conversation::Content, std::string> messageContent( const nlohmann::json& request );

        // ---- Events of the process's own --------------------------------------------------

        void sendState();

        /// The context the conversation takes now, counted by the agent; unknown with no model resident.
        void measureContext();

        /// The folders commands are given to read, for Settings to show; none while commands are off.
        nlohmann::ordered_json programFoldersShown() const;

        /// The container and program folders a project's program runs with, opened apart from the commands' own.
        std::expected<ProgramRunner::Setup, std::string> openProgramSetup() const;

        nlohmann::json conversationFolder() const;

        /// The tools the person allowed for the open chat, by name.
        nlohmann::ordered_json allowedForChat() const;

        void sendConversations();

        /// Every stored chat as the lists show it, each project's plan with the chat that last worked on it.
        nlohmann::json chatsListed() const;

        /// `projects.list`: every project's record, the most recently changed first; each project's folder is a root the
        /// Project Explorer may show.
        void sendProjects();

        /// The projects, the chats, the session's state and the activity, after a change to where chats are.
        void sendWorkspace();

        /// `activity.list`: the workspace's and every project's events, newest first, the latest 200 before @p before
        /// (an event's time), or the latest 200 when it is empty.
        void sendActivity( const std::string& before );

        /// What is installed, and, when asked for, what the publisher offers.
        void sendModels( bool online );

        // ---- Writing ----------------------------------------------------------------------

        void sendError( std::string_view text, nlohmann::ordered_json during );

        /// One message, one line. Text the model wrote that is not valid UTF-8 is replaced rather than ending the line.
        void send( std::string_view type, nlohmann::ordered_json fields );

        // ---- Small facts ------------------------------------------------------------------

        /// Where an error happened, for the page to show it there.
        nlohmann::ordered_json workName() const;

        /// A context change rebuilds the model it already holds; anything else that loads, loads.
        std::string_view loadTask() const;

        static std::string_view finishName( GenerateStatus status );

        static std::string_view answerName( ToolAnswer answer );

        /// To the millisecond: the store lists conversations by it, and two can change within a second.
        static std::string timestamp();

        static std::string_view roleName( Role role );

        /// Keeps the turn's pictures with the open chat first.
        nlohmann::json turnToJson( const Turn& turn );

        Turn turnFromJson( const nlohmann::json& stored, const std::string& chat ) const;

        /// The turn in flight, as its rounds come to it.
        struct TurnRecord
        {
            int rounds{ 0 };
            double prefill_ms{ 0.0 };
            int tokens{ 0 };
            int decoded_tokens{ 0 };
            double decode_seconds{ 0.0 };
            GenerateStatus last_status{ GenerateStatus::Success };
            bool last_called{ false };
            std::string thought;
            std::string answer;
        };

        Settings settings_;
        SettingsFile settings_file_;
        std::vector<std::string> settings_problems_;
        std::expected<MilaLicense, std::string> license_;
        Mila::Deployment::AllowedDevices devices_;

        ResidentAgent model_;

        // The quantization asked for when the resident model loaded, applied again when it reloads.
        std::optional<WeightQuantization> loaded_quantization_;

        // Why the model the settings remember did not open; empty once one does.
        std::string no_model_reason_;

        ConversationStore store_;

        // The pictures of those conversations, beside them.
        ChatPictures chat_pictures_;

        ProjectStore projects_;

        /// What Mila knows of the person, beside the settings (AssistantPersonRecord.md 2).
        PersonRecord person_record_;

        /// The record as the open chat was given it when it opened, fixed for the chat (AssistantPersonRecord.md 4).
        std::string person_view_;

        // Each project's, and each loose chat's, folder for its commands' home (commandsFolder).
        std::filesystem::path commands_;

        // The Workspace's journal: its events that belong to no project (AssistantWorkspaceNodes.md 2).
        Journal activity_;

        // Where new projects are made when the command line names it (a test workspace); unset, newProjectsFolder asks
        // the platform each time.
        std::optional<std::filesystem::path> projects_folder_;
        std::filesystem::path prompts_;
        std::ostream& out_;
        SearchKeyStore search_key_store_;

        /// Where the key was kept before the credential store held it; read only to move it.
        SearchKeyFile search_key_file_;

        // Every tool the session can run, by name, with what it declares it needs; offered when the prompt describes it.
        std::map<std::string, RegisteredTool> handlers_;

        // The chat's prompt as read, its passages kept by the tools offered; and its tools as described, for the line
        // each call is shown with.
        PromptFile prompt_;
        std::vector<PromptTool> prompt_tools_;
        std::vector<Mila::Agents::Tool> milo_tools_;

        // Set while the person has given a search key; the web_search tool is offered only then.
        std::optional<WebSearch> web_search_;

        // Set while commands are on and MXC opened (ContainedPrograms.md 4.11); one container for every
        // conversation, since it keeps what it checked of each folder between runs. Why it did not open, otherwise.
        std::shared_ptr<const Mila::Agents::ProgramContainer> container_;
        std::string container_problem_;
        Mila::Agents::ProgramFolders programs_;

        // What a command here can use, said to the model while run_command is offered (ProgramSetup::toolsLine).
        std::string command_tools_;
        std::mutex output_mutex_;

        RequestQueue queue_;

        // The pictures the page attached, opened by a thread of their own, and whether the resident model takes any: that
        // thread may not ask the model, which a load can replace meanwhile.
        AttachedPictures attached_pictures_;
        RequestQueue attachment_queue_;
        std::mutex picture_model_mutex_;
        std::string picture_model_;
        bool picture_model_reads_{ false };

        // Locks the model's memory while Mila is in use and lets it go when it is not (Deployment.md 12.10); what it
        // brings back first is the page's "Getting ready".
        MemoryHolder memory_holder_{ [this]( std::size_t done, std::size_t total )
            {
                send( "progress", { { "task", "restore" }, { "label", "Getting ready" }, { "done", done }, { "total", total } } );
            } };

        // Set by the reading thread when it accepts a turn, or this thread when Mila replies on its own, and cleared by
        // this thread when the turn is done.
        std::atomic<bool> busy_{ false };
        std::atomic<bool> stop_asked_{ false };

        // Whether the turn under way is a reply of Mila's own, which the person's message stops rather than waits for
        // (2026-12-19: the conversation with the master is realtime). Under
        // reply_start_mutex_, with busy_'s change at the start of a turn.
        std::mutex reply_start_mutex_;
        bool own_reply_{ false };

        // Replaced at the start of each turn and requested by the reading thread.
        std::mutex stop_mutex_;
        std::stop_source stop_;

        // Read by the reading thread only under approval_mutex_.
        std::mutex approval_mutex_;
        std::optional<Approval> approval_;

        Work work_{ Work::None };
        std::string load_label_;

        // The model a load is opening, while it does, so the page names it before it is resident.
        std::string loading_;

        // The tokens the conversation takes in the context: counted between turns, said by each round within one.
        std::optional<dim_t> context_used_;

        /// The model an install is bringing in, by its name, and as a person reads it: its display name when the
        /// publisher's list gave one.
        std::string install_model_;
        std::string install_name_;

        /// The publisher's list last fetched, sent again after an install or remove with what is installed made current,
        /// and its suggestion; null until it is fetched.
        nlohmann::json published_;
        nlohmann::json published_suggested_;

        /// The install's whole download from that list (zero when it did not say), the bytes of the files it has
        /// finished, and the tenth of a percent last said.
        std::uint64_t install_download_bytes_{ 0 };
        std::uint64_t install_finished_bytes_{ 0 };
        int install_per_mille_{ -1 };

        // Set by this thread around an install; the reading thread asks it to stop only while one runs. A Cancel also
        // asks that what arrived be deleted; the window closing keeps it.
        std::atomic<bool> installing_{ false };
        std::atomic<bool> install_stop_asked_{ false };
        std::atomic<bool> install_discard_asked_{ false };

        // The folder the chat's grant holds, in UTF-8, once it has one (AssistantInterface.md 5.5).
        std::optional<std::string> conversation_folder_;

        // How far: read until the person allows a change in it, for this chat only.
        Mila::Agents::FolderAccess conversation_folder_access_{ Mila::Agents::FolderAccess::Read };

        // The folder last said to have no commands, since its `.mila` could not be kept from them; said once.
        std::string commands_withheld_in_;

        // Whether the chat holds its folder because its project does (AssistantInterface.md 10).
        bool conversation_folder_from_project_{ false };

        // The folder the person chose in answer to request_folder, until its call takes it. Under approval_mutex_.
        std::optional<std::string> chosen_folder_;

        // The place the person chose in answer to open_place, until its call takes it. Under approval_mutex_.
        std::optional<nlohmann::json> chosen_place_;

        // Whether a grant can hold a folder on this computer: true on Windows and macOS, false where the grant has no
        // file checks (ToolCalling.md 3.4), when no tool that needs one is offered. Found by asking for one.
        bool folders_enforced_ = []
            {
                try
                {
                    Mila::Agents::ToolGrant probe( { { std::filesystem::temp_directory_path(), Mila::Agents::FolderAccess::Read } }, false );

                    return true;
                }
                catch ( const std::invalid_argument& )
                {
                    return false;
                }
            }();

        // The plan of the project in focus, as its file holds it (Assistant.ProjectPlan); none in the Workspace.
        ProjectPlan plan_;

        // The plan a chat stored before 2026-12-26 was kept with, stored again as it was; null for any other chat.
        nlohmann::json conversation_plan_;

        // What the setup has to accomplish, in the setup's own chat (Assistant.SetupSteps' toJson); null in any other.
        nlohmann::json setup_steps_;

        // The conversation the session's history belongs to; empty until its first turn.
        std::string conversation_id_;
        std::string conversation_title_;

        // Named by Mila or the person; a chat stored before names were kept counts as named (AssistantInterface.md 4.7).
        bool conversation_named_ = true;

        // The day and the place as the model was last told them (appSays); empty when it has not been.
        std::string day_said_;
        std::string place_said_;

        // The last entry of each project's journal the model has been told of, by the project's id, and the Workspace's under
        // an empty one: a project with none is one this conversation has not been in. And as it was before the message under way.
        std::map<std::string, std::string> actions_told_;
        std::map<std::string, std::string> actions_told_before_;

        // What Mila wrote of each project session of this chat at its end, by project id: `summary` and whether the chat
        // had read from outside, `exposed` (AssistantMasterSession.md 4.3). The rest of a session is read from its calls.
        nlohmann::json conversation_project_sessions_ = nlohmann::json::object();

        // When the person last wrote, for the quiet gap that ends a chat, judged as the next message arrives; a gap's
        // length is to be set in test runs (AssistantMasterSession.md 5), and this is the starting value.
        std::optional<std::chrono::system_clock::time_point> last_message_;
        static constexpr std::chrono::hours kQuietGap{ 4 };

        // Who named it, `mila` or `person`, shown beside its title; empty for one stored before it was kept.
        std::string conversation_named_by_;

        // Whether its name was given with something from outside in the model's conversation (AssistantWhatTheModelIsTold.md 5.2).
        bool conversation_title_marked_{ false };

        // The person allowed commands with no network in the project's own folder for the rest of this chat. The gate
        // keeps no such answer for run_command, which can reach the network, so the session keeps it.
        bool commands_allowed_for_chat_ = false;
        std::string conversation_created_;

        // When the setup's chat ended with the setup, or empty: what the person writes there next starts their first chat
        // of their own (AssistantOnboarding.md 4.4). Every other chat can be resumed (AssistantInterface.md 4.7).
        std::string conversation_ended_;

        // The project in focus, which the person's last message named, or empty for the Workspace; the project tools and
        // folder follow it (AssistantMasterSession.md 4.2).
        std::string conversation_project_;

        // The chat's context, where it is kept: one project, or empty for the Workspace. A message written in another
        // context begins a new chat there; a project made from a Workspace chat takes the chat with it
        // (2026-12-15: a chat's context is a project or the Workspace).
        std::string conversation_context_;

        nlohmann::json conversation_messages_ = nlohmann::json::array();
        nlohmann::json conversation_links_ = nlohmann::json::array();

        // The turn in flight.
        int turn_number_{ 0 };
        int call_number_{ 0 };
        std::string turn_id_;
        int round_{ 0 };
        TurnRecord turn_;
        nlohmann::json turn_calls_ = nlohmann::json::array();

        // Everything the turn's rounds read and wrote, when the person keeps it (ToolCalling.md 4.1).
        std::optional<RoundRecord> round_record_;
        std::string announced_call_id_;

        // The conversation the kit's description was last given in, so read_app gives it once a conversation.
        std::string kit_given_in_;

        // Set by a call that changed what the chat is offered, applied once its result is in (offerToolsWhenSafe).
        bool tools_changed_in_call_{ false };

        // Set by a call whose change to the system prompt or the tools waits for the turn's end: the prompt's start is
        // what every round of a turn reuses, so a change there makes the next round read the whole prompt again.
        bool tools_changed_for_next_turn_{ false };

        // Set by the call that ended the setup: the reply that follows is the interview's last, and the chat goes on
        // under the general prompt once the turn is over (round 13).
        bool setup_ended_in_turn_{ false };

        // The reply under way compacted the conversation, so the chat rolls over once it ends (rollOverChat).
        bool compacted_in_turn_{ false };

        /// The model the setup installs, the suggestion from the model hub's list; null until it is listed, or when none
        /// runs here.
        nlohmann::json published_onboarding_;

        // Set while the onboarding worker runs, by it.
        std::atomic<bool> onboarding_working_{ false };

        // Set once the page says the person reached the end of the panes; the interview waits for it.
        bool panes_done_{ false };

        // Whether the page's first `ready` has been answered: the remembered model opens after it, not before, so the
        // window shows the workspace while the model loads (walk 26, 2026-11-30).
        bool ready_answered_{ false };

        // Set when the person agreed to the download while the worker was still listing.
        bool agree_pending_{ false };

        // The Project Explorer's listing and watching, answered on the reading thread (AssistantProjects.md 4.4); it
        // stops watching before anything it writes to goes.
        ProjectExplorer explorer_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); },
            [this]( const std::string& project, bool made, const std::string& name )
            {
                queue_.push( { { "type", kFileChanged }, { "project", project }, { "made", made }, { "name", name } } );
            } };

        // The programs with a window running beside Mila, from a chat or the Programs list (AssistantWindowPrograms.md 5):
        // said to the window, which hides Mila from screen capture while any runs, and ended with Mila. Before the
        // program runner, which runs them through it, so it goes after.
        // How the programs a chat's run_program opened ended, kept until the model reads it. Before the window runs,
        // whose threads write it, so it goes after them.
        ProgramResults program_results_;

        WindowRuns window_runs_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); } };

        // A project's programs, run in the container once granted, answered on the reading thread too (AssistantProjects.md
        // 4.6.1). Its container is its own, opened at its first run, so running a program does not hang on the commands
        // setting. The workspace is the folder commands_ lies in.
        ProgramRunner program_runner_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); },
            commands_.parent_path(), [this] { return openProgramSetup(); }, window_runs_ };

        // The person's own git status of a project's root, read by their Git in a container of its own on the reader's
        // thread, so neither the reading thread nor a reply waits on it (AssistantProjects.md 4.1).
        GitStatusReader git_status_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); },
            commands_.parent_path(), [this] { return openProgramSetup(); } };

        // A project's app from its App/, and its records kept up to date with its files, on a thread of its own
        // (AssistantProjectApps.md 4.2, 5).
        RecordMaker record_maker_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); } };

        // The project's data tools: an app's calls answered on the reading thread, the model's on the reply's (5).
        DataTools data_tools_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); } };

        // What search_workspace finds, and the ids it gave in the model's conversation (AssistantWhatTheModelIsTold.md 5).
        WorkspaceSearch workspace_search_{ store_, projects_, data_tools_, person_record_ };

        // Each change Mila makes to a project's files, kept as a version of the project (AssistantProjects.md 3.1).
        ChangeRecorder change_recorder_{ [this]( std::string text )
            {
                Mila::Logging::Logger::warning( text );
                send( "info", { { "text", std::move( text ) } } );
            } };

        // How many versions of the project's app were refused in this reply, and how many may be before it stops (4.6).
        static constexpr int kMostAppVersionsRefused = 3;
        int app_versions_refused_{ 0 };

        // A project's app read and changed by Mila, each new version checked by the window first (4.6).
        AppChanges app_changes_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { send( type, std::move( fields ) ); } };

        // Last, so they are joined before anything they use is destroyed.
        std::jthread onboarding_worker_;
        std::jthread attachment_worker_;
    };
}
