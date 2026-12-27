/**
 * @file Assistant.IgnoreRules.ixx
 * @brief Which of a root's files the Project Explorer leaves out (AssistantProjects.md 4.2): the root's own
 *        `.gitignore` files, read as git's gitignore documentation describes them, over a default list.
 */

export module Assistant.IgnoreRules;

import std;

namespace Mila::Assistant
{
    /**
     * @brief Whether a glob pattern matches a path, both with `/` between their parts, as a `.gitignore` pattern
     *        matches: `*` and `?` never cross a `/`, `[...]` is a class, `\` takes the next character as it is, and a
     *        `**` that is a whole part matches any number of folders.
     *
     * @param fold_case Letters match whatever their case, as git matches on a file system that ignores case.
     */
    export bool globMatches( std::string_view pattern, std::string_view path, bool fold_case );

    /**
     * @brief The ignore rules that apply to one folder's entries: the default list, then each `.gitignore` from the root
     *        down to that folder, a deeper file's rules over a higher one's and a later rule over an earlier one.
     *
     * The default list comes first, so a person's `!build/` brings back a folder it leaves out. Paths are relative to
     * the root, in UTF-8 with `/` between their parts. What git reads beyond the root's own files -- the person's
     * global excludes, `.git/info/exclude` -- is not read, since history reads none of the person's git configuration
     * (AssistantProjects.md 3.5).
     */
    export class IgnoreRules
    {
    public:

        /// Rules matched by case on Linux, and whatever the case on Windows and macOS, whose file systems ignore it.
        IgnoreRules();

        /**
         * @brief The rules for the entries of @p folder, `""` for the root: the default list and every `.gitignore`
         *        from the root down to @p folder itself. A file that cannot be read adds nothing.
         */
        static IgnoreRules forFolder( const std::filesystem::path& root, std::string_view folder );

        /// The default list alone, over which a folder's `.gitignore` files are added from the root down.
        static IgnoreRules defaults();

        /// One `.gitignore`'s text, whose patterns are relative to @p base, the folder it is in (`""` for the root).
        void add( std::string_view text, std::string_view base );

        /// Whether @p path is ignored by the rules themselves, its folders above it not considered.
        [[nodiscard]] bool ignores( std::string_view path, bool is_folder ) const;

        /**
         * @brief Whether @p path is ignored, by its own rules or because a folder above it is: a file inside an
         *        ignored folder cannot be brought back, as git's documentation says.
         */
        [[nodiscard]] bool ignoresWithin( std::string_view path, bool is_folder ) const;

        /// `.git` and `.mila`, never shown and never recorded, whatever the rules say (AssistantProjects.md 3.6, 4.2).
        [[nodiscard]] static bool alwaysHidden( std::string_view name );

    private:

        /// One pattern of a `.gitignore`, as its line was read.
        struct Rule
        {
            std::string pattern;
            std::string base;
            bool negated{ false };
            bool folders_only{ false };
            bool anchored{ false };
        };

        std::vector<Rule> rules_;
        bool fold_case_;
    };

    /**
     * @brief Of the files @p written, paths relative to @p root with `/` or `\` between their parts, those the root's
     *        ignore rules now leave out, each once, in the order given: what git and the project's history would not
     *        keep (AssistantProjects.md 4.2; walk, 2026-12-07, a `.gitignore` Mila wrote that left out `src/`).
     */
    export std::vector<std::string> ignoredOf( const std::filesystem::path& root, std::span<const std::string> written );

    /**
     * @brief The open folders a change to the entry @p path asks the Project Explorer to read again, each once: the
     *        folder that lists it, when it was added, removed or renamed (@p named); and when it is a `.gitignore`,
     *        however it changed, every open folder at or below its own, whose entries it may now leave out or bring back
     *        (walk, 2026-12-07: a `.gitignore` Mila rewrote left the tree as it was).
     *
     * @param path The entry, relative to the root with `/` between its parts.
     * @param open The folders open in the tree, `""` for the root.
     */
    export std::vector<std::string> foldersToReread( std::string_view path, bool named, const std::set<std::string>& open );
}
