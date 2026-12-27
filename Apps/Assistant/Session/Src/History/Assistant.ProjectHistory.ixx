/**
 * @file Assistant.ProjectHistory.ixx
 * @brief A project's history: its files after each change, and putting them back (AssistantProjects.md 3).
 */

export module Assistant.ProjectHistory;

import std;
import Assistant.FileChange;
import Assistant.HistoryVersion;
import Assistant.VersionOrigin;

namespace Mila::Assistant
{
    /**
     * @brief The versions of one project's files, one after another, kept as a git repository in the project folder's
     *        `.mila/History` and read by nobody's git configuration.
     *
     * A person's own repository in the folder is never read or written, and is recorded by neither its `.git` nor its
     * `.gitattributes`: a file is kept and put back byte for byte. What the ignore rules leave out is not recorded, but
     * a file once recorded stays so when a rule later names it, as git does. Empty folders are not recorded.
     *
     * A restore never overwrites or removes what the history holds no copy of: such a file is left as it is and named.
     * Nor does it remove a file the restored version's own ignore rules left out, which that version cannot say was not
     * there.
     * It is for the caller to restore only when no command is running in the project.
     *
     * Each call opens the repository and closes it, so nothing is held between them. Calls on one object are taken in
     * turn; a folder is to have one object, since two would refuse each other's writes.
     */
    export class ProjectHistory
    {
    public:

        /// A larger file is not recorded: every version of one would be kept whole.
        static constexpr std::uint64_t kMostFileBytes = 50 * 1024 * 1024;

        /// A version's new files may take at most one part in this many of the drive's free space, so that keeping the
        /// history of a large folder never fills the person's drive.
        static constexpr std::uint64_t kFreeSpaceParts = 2;

        /// What a record() made.
        struct Recorded
        {
            /// The version made; empty when no file had changed, or when it was stopped.
            std::string version;

            bool stopped{ false };

            /// The files changed or present that this version does not hold as they are, each with why.
            std::map<std::string, std::string, std::less<>> left_out;
        };

        /// What a restore() did.
        struct Restored
        {
            /// The version the restore made; empty when nothing differed.
            std::string version;

            /// The version made first of changes not yet recorded; empty when there were none.
            std::string saved_first;

            std::vector<FileChange> files;

            /// The files not put back, each with why.
            std::map<std::string, std::string, std::less<>> not_restored;
        };

        explicit ProjectHistory( std::filesystem::path root, std::uint64_t most_file_bytes = kMostFileBytes,
            std::uint64_t free_space_parts = kFreeSpaceParts );

        ProjectHistory( const ProjectHistory& ) = delete;
        ProjectHistory& operator=( const ProjectHistory& ) = delete;

        /**
         * @brief Record the project's files as they are now, when any changed since the last version.
         *
         * The first record in a project is a version whatever it holds, so what comes after can be undone.
         *
         * @param stop Ends it with no version made. The next goes on from the files already kept.
         * @throws std::runtime_error when the history cannot be read or written, or the drive has too little room; the
         *         project's files are not touched.
         */
        Recorded record( const VersionOrigin& origin, std::stop_token stop = {} );

        /**
         * @brief Put files back to how a version left them, as a new version on top.
         *
         * Changes not yet recorded are recorded first, as the person's, so a restore is itself undone by another.
         *
         * @param version The version's id, as versions() gives it.
         * @param paths   The files, or folders of files, to put back; empty for all of them.
         * @throws std::runtime_error when there is no such version, or the history cannot be read or written.
         */
        Restored restore( std::string_view version, std::span<const std::string> paths, const VersionOrigin& origin );

        /**
         * @brief The versions, newest first.
         *
         * @param path A file, for only the versions that changed it; empty for every version.
         */
        [[nodiscard]] std::vector<HistoryVersion> versions( std::size_t most, std::string_view path = {} ) const;

        /// The files a version changed, by path.
        [[nodiscard]] std::vector<FileChange> changes( std::string_view version ) const;

    private:

        std::filesystem::path root_;
        std::uint64_t most_file_bytes_;
        std::uint64_t free_space_parts_;
        mutable std::mutex mutex_;
    };
}
