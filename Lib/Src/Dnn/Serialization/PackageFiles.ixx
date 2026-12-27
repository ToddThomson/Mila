/**
 * @file PackageFiles.ixx
 * @brief The files of a model's package other than its weights, found by the name each has in the package.
 */

export module Serialization.PackageFiles;

import std;
import Core.FilePath;

namespace Mila::Dnn::Serialization
{
    /**
     * @brief Where a package's files are on disk, by the name each has in the package.
     *
     * A package unpacked in a directory keeps each file under its own name beside the weights; the model store keeps
     * each under its content's digest, so a model that reads a file beside its weights (Qwen 4's n-gram tables and
     * expert ranking) is given the paths rather than a directory.
     */
    export class PackageFiles
    {
    public:

        /**
         * @brief A package unpacked in a directory: each file is the name it has there.
         *
         * @param directory The directory the package's files are in.
         */
        static PackageFiles inDirectory( std::filesystem::path directory )
        {
            PackageFiles files;
            files.directory_ = std::move( directory );

            return files;
        }

        /**
         * @brief The package whose weights are at @p weights, unpacked in their directory.
         *
         * @param weights The package's weights file.
         */
        static PackageFiles besideWeights( const std::filesystem::path& weights )
        {
            return inDirectory( weights.parent_path() );
        }

        /**
         * @brief Files kept at paths that are not their names, as the model store keeps them.
         *
         * @param paths Each file's path on disk, keyed by its name in the package.
         */
        static PackageFiles atPaths( std::map<std::string, std::filesystem::path, std::less<>> paths )
        {
            PackageFiles files;
            files.paths_ = std::move( paths );

            return files;
        }

        /**
         * @brief A package not on disk yet, its files known by name alone, as a plan reads them from a hub's manifest
         *        before anything is downloaded.
         *
         * @param names The files' names in the package.
         */
        static PackageFiles declared( const std::vector<std::string>& names )
        {
            PackageFiles files;

            for ( const std::string& name : names )
                files.paths_.emplace( name, std::filesystem::path{} );

            return files;
        }

        /**
         * @brief Whether the package has a file of this name, on disk or declared.
         *
         * @param name The file's name in the package.
         */
        [[nodiscard]] bool has( std::string_view name ) const
        {
            if ( !directory_.empty() )
            {
                std::error_code ignored;

                return std::filesystem::exists( directory_ / name, ignored );
            }

            return paths_.contains( name );
        }

        /**
         * @brief The file's path on disk, or nothing when the package has no file of that name on disk.
         *
         * @param name The file's name in the package.
         */
        [[nodiscard]] std::optional<std::filesystem::path> find( std::string_view name ) const
        {
            if ( !directory_.empty() )
            {
                std::filesystem::path path = directory_ / name;
                std::error_code ignored;

                if ( !std::filesystem::exists( path, ignored ) )
                    return std::nullopt;

                return path;
            }

            const auto found = paths_.find( name );

            if ( found == paths_.end() || found->second.empty() )
                return std::nullopt;

            return found->second;
        }

        /// The files' description in a refusal: the directory, or that they are the store's.
        [[nodiscard]] std::string describe() const
        {
            return directory_.empty() ? std::string( "the installed package" ) : Core::utf8FromPath( directory_ );
        }

    private:

        PackageFiles() = default;

        std::filesystem::path directory_;
        std::map<std::string, std::filesystem::path, std::less<>> paths_;
    };
}
