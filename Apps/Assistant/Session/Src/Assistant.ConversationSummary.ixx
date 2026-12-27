/**
 * @file Assistant.ConversationSummary.ixx
 * @brief What the workspace reads of a stored conversation: how far its plan came, how its last reply began and ended,
 *        the files its calls wrote and what left the computer (Specifications/Apps/Assistant/AssistantInterface.md 10).
 */

export module Assistant.ConversationSummary;

import std;
import nlohmann.json;
import Assistant.TaskPlan;

namespace Mila::Assistant
{
    /**
     * @brief A stored conversation's summary, as `conversations.list` carries it beside the conversation's id.
     *
     * Returns an object of nine fields, each read from what the store already holds:
     * - `progress`: `{steps, finished, current}` for a plan, `current` the step it was at (the step in progress, else
     *   the first pending) or null once every step is done or skipped; null with no plan.
     * - `plan`: `[{text, status}]`, the plan's steps in order as they stand; null with no plan. Both are read only from a
     *   chat stored while a plan was kept with its chat; a project's own plan is given by givePlan().
     * - `finish`: how the last reply ended (`turn.end`'s values), or null before any reply.
     * - `reply_start`: the last reply's answer as its first line on a list would show it, white space run together, at
     *   most 160 bytes and never cut inside a character; null before any reply, or for one with no answer.
     * - `failure`: what the last reply failed at, as a line the person reads beside a step the plan holds as failed:
     *   "Failed: " and the command for run_command or the call's summary for another, from the last call that failed
     *   and was not declined; "Mila stopped without finishing." for a reply with no such call and no words; else null.
     * - `wrote`: `[{path, tool, time, written}]`, each file a call wrote or edited and that call did not fail, once
     *   each, the most recently written last, with the last write's time and the file it left (Assistant.Creations'
     *   fileRecord; null for a write stored before). The path is as the call named it, relative to the conversation's
     *   folder. The session replaces `written` with `disk` before the page sees it.
     * - `sent`: `[{kind, what, where, time}]`, each thing that left the computer from this chat, oldest first, at most
     *   the latest 50: a page read, a search, a command given the network, or a link the person opened. `time` is null
     *   for a call stored before calls had one. A call the person declined sent nothing and is left out.
     * - `offers`: each offer Mila made on a call (Assistant.Offers' offersIn), with the `message` and `call_id` it is
     *   kept on, oldest first.
     * - `setup`: for the setup's chat, the names of what the setup has still to accomplish, empty once it is over
     *   (Assistant.SetupSteps' outstandingIn); null for every other chat.
     * - `sessions`: `[{project, started, updated, wrote, commands, app, progress, summary, summary_exposed}]`, the chat's
     *   project sessions in the order they began (AssistantMasterSession.md 4.3): each project a call changed in -- a
     *   file written or edited, a command run, its app written or a plan made or moved on -- with the first and last such
     *   call's time, the files written there as `wrote` lists them, how many commands ran, whether the app was written,
     *   the plan's `progress` when it was made there, and Mila's summary from the chat's end (`project_sessions`) or null.
     *
     * Anything the conversation holds in another shape is read as absent, so one malformed call hides nothing else.
     */
    export nlohmann::json summarizeConversation( const nlohmann::json& conversation );

    /**
     * @brief Give a project's one plan to the chat that last worked on it, in a list of summaries.
     *
     * That chat, and its session in the project, take the plan's `plan` and `progress`. Every other chat of the project loses
     * the one it was stored with, which the project's has replaced.
     *
     * @param conversation The chat that last worked on the plan; one no longer stored leaves the plan with no chat.
     */
    export void givePlan( nlohmann::json& conversations, std::string_view project, std::string_view conversation, const TaskPlan& steps );

    /**
     * @brief `conversation.loaded` for a chat only viewed, read from the store, the session keeping the active chat
     *        (AssistantInterface.md 4.7): `id`, `title`, `model`, `folder` (as stored), `project`, `messages`, `plan` (as
     *        a chat stored with one of its own has it, else null), `ended`
     *        (the setup's chat, which hands off to a new chat) and `view` true.
     */
    export nlohmann::json viewedConversation( const nlohmann::json& conversation );
}
