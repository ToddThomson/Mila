/**
 * @file ToolGrant.ixx
 * @brief What one allowed tool call may reach -- folders, read-only or read-write, whether the network, and whether
 *        programs -- and the object the tool reaches them through, with the room its result has.
 */

export module Agents.ToolGrant;

import std;
import Agents.ContainedRun;
import Agents.FolderAccess;
import Agents.GrantFolder;
import Agents.FolderEntry;
import Agents.GrantFile;
import Agents.GrantFileSystem;
import Agents.GrantPath;
import Agents.GrantPathForm;
import Agents.GrantRefusal;
import Agents.ProgramContainer;
import Agents.ProgramFolders;
import Agents.ProgramRequest;
import Agents.ProgramResult;
import Agents.ResultRoom;
import Agents.ToolNeeds;
import Networking.HttpTransport;
import Networking.HttpTransportBackend;
import Networking.PublicAddress;

namespace Mila::Agents
{
    // Not exported, and of module linkage rather than internal, since the exported class's members use them.
    namespace ToolGrantDetail
    {
        /// An open file or folder, closed when this goes.
        class HeldHandle
        {
        public:

            HeldHandle() noexcept = default;

            explicit HeldHandle( GrantFileSystem::NativeHandle handle ) noexcept
                : handle_( handle )
            {
            }

            HeldHandle( HeldHandle&& other ) noexcept
                : handle_( std::exchange( other.handle_, GrantFileSystem::kNoHandle ) )
            {
            }

            HeldHandle& operator=( HeldHandle&& other ) noexcept
            {
                if ( this != &other )
                {
                    GrantFileSystem::close( handle_ );
                    handle_ = std::exchange( other.handle_, GrantFileSystem::kNoHandle );
                }

                return *this;
            }

            ~HeldHandle()
            {
                GrantFileSystem::close( handle_ );
            }

            [[nodiscard]] GrantFileSystem::NativeHandle get() const noexcept
            {
                return handle_;
            }

            [[nodiscard]] GrantFileSystem::NativeHandle release() noexcept
            {
                return std::exchange( handle_, GrantFileSystem::kNoHandle );
            }

        private:

            GrantFileSystem::NativeHandle handle_{ GrantFileSystem::kNoHandle };
        };

        inline std::filesystem::path pathFromUtf8( std::string_view text )
        {
            return std::filesystem::path( std::u8string( reinterpret_cast<const char8_t*>( text.data() ), text.size() ) );
        }

        /// Whether a path's first name is where a full path starts: a drive ("D:") on Windows, "/" elsewhere. Neither
        /// form gives the other's as a name of a relative path ("D:" is an ordinary name on a Mac).
        inline bool isRoot( std::string_view name ) noexcept
        {
            return GrantFileSystem::kPathForm == GrantPathForm::Windows ? name.size() == 2 && name[ 1 ] == ':' : name == "/";
        }

        inline std::vector<std::string> pathNames( std::string_view path )
        {
            return grantPathNames( path, GrantFileSystem::kPathForm );
        }
    }

    /**
     * @brief The grant a tool acts through (ToolCalling.md 3.4): it opens files and makes connections, and checks
     *        each at that moment.
     *
     * A path is accepted in one form only, the platform's (grantPathNames): a full path -- from a drive letter on
     * Windows, from the root on macOS and Linux -- or a path relative to the first folder granted. A file or folder is
     * opened, the final path the operating system reports for the open handle is taken, and it is kept only when that
     * path lies within a granted folder's own path in stored names, taken when the grant was made -- or, on a volume
     * that ignores case, when the file's own path in stored names does. Short names, differences of case, symbolic
     * links, junctions, firmlinks and mount points all lead to that path; Linux's links in /proc are never followed.
     * A file with more than one name on disk -- a hard link -- is refused, since the name reported may
     * be one inside while another is outside. A file or folder is created only in a folder already opened and
     * checked, and never through a name that already exists, a link included.
     *
     * An off-limits folder (GrantFolder) is refused in the same way, by where the open file or folder lies, and is
     * left out of what a list and a walk give.
     *
     * No file is written under a name git keeps for itself, `.git`, a folder or a file, inside a granted folder,
     * whatever name led there: a write there can break a repository or rewrite its history unseen. Reading it is
     * allowed, and so is git itself, run as a program.
     *
     * The network reaches public addresses only (isPublicAddress), decided on each connection as it is made, a
     * redirect's included, and never through a proxy.
     *
     * A program runs only through the container the grant holds, held to the same folders and network, and given
     * the program folders to read; no file tool reaches those (ContainedPrograms.md 4.1, 4.6).
     *
     * A refusal throws, naming the path as the model gave it; the gate gives the model the message as the call's
     * error. Copies share nothing that can change but the container, which keeps what it checked of each folder
     * between runs.
     */
    export class ToolGrant
    {
    public:

        /// Called for each name a walk finds: a file's false ends the walk; a folder's false leaves it unentered.
        using Visit = std::function<bool( std::string_view relative, const FolderEntry& entry )>;

        /// A grant of nothing: no folder and no network.
        ToolGrant() = default;

        /**
         * @brief A grant of these folders and, when asked for, the network.
         *
         * Each folder's own final path is taken now; everything a tool opens is held to those.
         *
         * @throws std::invalid_argument for a folder, an off-limits one too, that does not exist, is not a folder, or
         *         whose final path the operating system cannot report; for an off-limits folder not directly inside a
         *         granted one; and for any folder where this build cannot hold a tool to one.
         */
        ToolGrant( std::vector<GrantFolder> folders, bool network )
            : ToolGrant( std::move( folders ), network, {}, nullptr )
        {
        }

        /**
         * @brief A grant that also runs programs, through a container, with the folders their tools live in, the
         *        variables they need and the folder their home lies in.
         *
         * The program folders, variables and home are the application's to give, never the model's; each folder's
         * own final path is taken now. With no container, the grant refuses to run a program.
         *
         * @throws std::invalid_argument as the grant of folders alone does, for a program folder and the home too;
         *         and for a variable that is not NAME=value or names one the container writes (isContainerVariable).
         */
        ToolGrant( std::vector<GrantFolder> folders, bool network, ProgramFolders programs,
            std::shared_ptr<const ProgramContainer> container )
            : container_( std::move( container ) )
        {
            for ( auto& granted : folders )
            {
                final_paths_.push_back( folderFinalPath( granted.folder ) );
                folders_.push_back( std::move( granted ) );
            }

            for ( auto& folder : programs.folders )
            {
                program_final_paths_.push_back( folderFinalPath( folder ) );
            }

            if ( !programs.home.empty() )
            {
                program_home_final_path_ = folderFinalPath( programs.home );
                program_home_ = std::move( programs.home );
            }

            for ( GrantFolder& granted : folders_ )
            {
                for ( std::filesystem::path& folder : granted.off_limits )
                {
                    off_limits_final_paths_.push_back( offLimitsFinalPath( folder ) );
                }
            }

            for ( auto& variable : programs.environment )
            {
                const std::size_t equals = variable.find( '=' );

                if ( equals == 0 || equals == std::string::npos )
                {
                    throw std::invalid_argument( std::format( "'{}' is not a variable written NAME=value", variable ) );
                }

                if ( isContainerVariable( std::string_view( variable ).substr( 0, equals ) ) )
                {
                    throw std::invalid_argument( std::format( "{} is written by the container for every run, so it cannot be given",
                        variable.substr( 0, equals ) ) );
                }

                program_environment_.push_back( std::move( variable ) );
            }

            if ( network )
            {
                network_ = Mila::Networking::makeCheckedHttpTransport( []( std::span<const std::uint8_t> address )
                    {
                        return Mila::Networking::isPublicAddress( address );
                    } );
            }
        }

        /// The folders granted, each as the application named it, made absolute, and its access.
        [[nodiscard]] std::span<const GrantFolder> folders() const noexcept
        {
            return folders_;
        }

        [[nodiscard]] bool network() const noexcept
        {
            return network_ != nullptr;
        }

        /// Whether the grant holds a container to run programs through.
        [[nodiscard]] bool runsPrograms() const noexcept
        {
            return container_ != nullptr;
        }

        /// The program folders, each by its own final path.
        [[nodiscard]] std::span<const std::filesystem::path> programFolders() const noexcept
        {
            return program_final_paths_;
        }

        /// The variables the application gives every program, each NAME=value.
        [[nodiscard]] std::span<const std::string> programEnvironment() const noexcept
        {
            return program_environment_;
        }

        /// The folder a program's home and settings lie in, as the application named it, made absolute; empty when
        /// none was given or this grant does not run programs.
        [[nodiscard]] const std::filesystem::path& programHome() const noexcept
        {
            return program_home_;
        }

        /**
         * @brief The part of this grant a tool with these needs is given: folders only to a tool that reads or
         *        writes files, read-only unless it writes them, the network only to a tool that uses it, and the
         *        container and program folders only to a tool that runs programs.
         */
        [[nodiscard]] ToolGrant narrowedTo( const ToolNeeds& needs ) const
        {
            ToolGrant narrowed = *this;

            if ( !needs.reads_files && !needs.writes_files )
            {
                narrowed.folders_.clear();
                narrowed.final_paths_.clear();
            }
            else if ( !needs.writes_files )
            {
                for ( auto& folder : narrowed.folders_ )
                {
                    folder.access = FolderAccess::Read;
                }
            }

            if ( !needs.uses_network )
            {
                narrowed.network_.reset();
            }

            if ( !needs.runs_programs )
            {
                narrowed.container_.reset();
                narrowed.program_final_paths_.clear();
                narrowed.program_environment_.clear();
                narrowed.program_home_.clear();
                narrowed.program_home_final_path_.clear();
            }

            return narrowed;
        }

        /// This grant, for a call whose result has this room in the context.
        [[nodiscard]] ToolGrant withResultRoom( ResultRoom room ) const
        {
            ToolGrant given = *this;
            given.result_room_ = std::move( room );

            return given;
        }

        /// The room the call's result has; empty when the program running the tool gave none, as a test does.
        [[nodiscard]] const std::optional<ResultRoom>& resultRoom() const noexcept
        {
            return result_room_;
        }

        /**
         * @brief Runs a program held to this grant: its folders as granted, the program folders to read, the
         *        network only when granted, public addresses alone (ContainedPrograms.md 4.1).
         *
         * The request names the command and the folder it starts in, and nothing it names widens the grant.
         *
         * @throws std::invalid_argument for a folder in a form the grant refuses.
         * @throws std::runtime_error when the grant holds no container or no folder, the folder lies outside every
         *         granted folder, or the container refuses the run.
         */
        [[nodiscard]] ProgramResult runProgram( const ProgramRequest& request, std::stop_token stop ) const
        {
            if ( !container_ )
            {
                throw GrantRefusal( "this tool was granted no way to run programs" );
            }

            if ( folders_.empty() )
            {
                throw GrantRefusal( "this tool was granted no folder to run a program in" );
            }

            const ToolGrantDetail::HeldHandle start = openChecked( request.folder.empty() ? std::string_view( "." ) : request.folder, true );

            ContainedRun run;
            run.command_line = request.command_line;
            run.start_folder = GrantFileSystem::finalPath( start.get() );
            run.off_limits = off_limits_final_paths_;
            run.program_folders = program_final_paths_;
            run.environment = program_environment_;
            run.home = program_home_final_path_;
            run.network = network();
            run.time = request.time;
            run.output_bytes = request.output_bytes;

            for ( std::size_t index = 0; index < folders_.size(); ++index )
            {
                run.folders.push_back( GrantFolder{ final_paths_[ index ], folders_[ index ].access } );
            }

            return container_->run( run, stop );
        }

        /**
         * @brief Runs a program with a window of its own beside the application's, held to this grant, and waits until
         *        it ends, the person closes it or stop is requested (Apps/Assistant/AssistantWindowPrograms.md 5).
         *
         * The program is named by its path inside the granted folders and starts in the folder that holds it. The
         * container gives it its folders to read only, a scratch home and no network, whatever this grant holds.
         *
         * @param program The program's path, inside one of the granted folders.
         * @param stop Ends the run when requested, as the person ending it does.
         * @param interpreter The program that runs a script with a window, such as Python's pythonw.exe for a `.py`,
         *        chosen by the application, never the model; empty for a program that runs itself. It must lie in one of
         *        the program folders this grant holds, so the grant runs nothing it was not given.
         *
         * @throws std::invalid_argument for a path in a form the grant refuses.
         * @throws std::runtime_error when the grant holds no container or no folder, the program lies outside every
         *         granted folder, the interpreter outside every program folder, or the container cannot run it beside
         *         the application.
         */
        [[nodiscard]] ProgramResult runWindowProgram( std::string_view program, std::stop_token stop,
            const std::filesystem::path& interpreter = {} ) const
        {
            if ( !container_ )
            {
                throw GrantRefusal( "this tool was granted no way to run programs" );
            }

            if ( folders_.empty() )
            {
                throw GrantRefusal( "this tool was granted no folder to run a program in" );
            }

            std::filesystem::path final_path;

            // Closed before the run, so the program's own file is not held open while it runs.
            {
                const ToolGrantDetail::HeldHandle held = openChecked( program, false );
                final_path = GrantFileSystem::finalPath( held.get() );
            }

            const std::u8string path_text = final_path.u8string();
            const std::u8string name_text = final_path.filename().u8string();
            const std::string name( name_text.begin(), name_text.end() );

            ContainedRun run;
            run.command_line = "\"" + std::string( path_text.begin(), path_text.end() ) + "\"";

            if ( !interpreter.empty() )
            {
                std::filesystem::path held_folder = interpreter.parent_path();
                const std::filesystem::path folder_final = folderFinalPath( held_folder );
                const bool given = std::ranges::any_of( program_final_paths_,
                    [&folder_final]( const std::filesystem::path& folder ) { return isWithin( folder_final, folder ); } );

                if ( !given )
                {
                    throw GrantRefusal( std::format( "'{}' is not among the programs this tool was given", shown( interpreter ) ) );
                }

                const std::u8string interpreter_text = ( folder_final / interpreter.filename() ).u8string();
                run.command_line = "\"" + std::string( interpreter_text.begin(), interpreter_text.end() ) + "\" " + run.command_line;
            }
            run.start_folder = final_path.parent_path();
            run.off_limits = off_limits_final_paths_;
            run.program_folders = program_final_paths_;
            run.environment = program_environment_;
            run.home = program_home_final_path_;
            run.network = false;

            // Bounds only the check of its folders; the program itself runs until it ends.
            run.time = std::chrono::minutes( 2 );

            for ( std::size_t index = 0; index < folders_.size(); ++index )
            {
                run.folders.push_back( GrantFolder{ final_paths_[ index ], FolderAccess::Read } );
            }

            std::expected<ProgramResult, std::string> result = container_->runBeside( run, name, stop );

            if ( !result )
            {
                throw std::runtime_error( result.error() );
            }

            return std::move( *result );
        }

        /// Whether the grant's container runs a program with a window beside the application.
        [[nodiscard]] bool runsWindowPrograms() const noexcept
        {
            return container_ != nullptr && container_->runsWindowPrograms();
        }

        /**
         * @brief Opens an existing file to read.
         *
         * @throws std::invalid_argument for a path in a form the grant refuses.
         * @throws std::runtime_error when nothing is there, it is a folder, it lies outside every granted folder,
         *         or it has more than one name on disk.
         */
        [[nodiscard]] GrantFile openFile( std::string_view path ) const
        {
            ToolGrantDetail::HeldHandle held = openChecked( path, false );

            return GrantFile( held.release(), false );
        }

        /**
         * @brief Opens a file to read and replace, creating it, and the folders on its way, when asked to and it is
         *        not there.
         *
         * Nothing is truncated or created before the folder it lies in is checked: a folder's own final path must
         * lie within a folder granted read-write. Nothing under a `.git` is opened to write.
         *
         * @throws std::invalid_argument for a path in a form the grant refuses.
         * @throws std::runtime_error when it is not there and create is false, it is a folder, it or a folder on
         *         its way lies outside every folder granted read-write, or it has more than one name on disk.
         */
        [[nodiscard]] GrantFile openFileToWrite( std::string_view path, bool create ) const
        {
            requireFolders( path );

            if ( std::ranges::none_of( folders_, []( const GrantFolder& folder ) { return folder.access == FolderAccess::ReadWrite; } ) )
            {
                throw GrantRefusal( std::format( "this tool was granted its folders only to read, so it cannot write '{}'", path ) );
            }

            const std::vector<std::string> names = ToolGrantDetail::pathNames( path );
            const std::size_t base = !names.empty() && ToolGrantDetail::isRoot( names.front() ) ? 1 : 0;

            requireNoGitName( names, base == 1, path );

            if ( names.size() <= base )
            {
                throw std::runtime_error( std::format( "'{}' is a folder, not a file", path ) );
            }

            // The deepest folder on the way that exists: nothing below it is opened by its whole path.
            ToolGrantDetail::HeldHandle folder;
            std::size_t next = names.size() - 1;

            for ( ;; --next )
            {
                const std::vector<std::string> on_the_way( names.begin(), names.begin() + static_cast<std::ptrdiff_t>( next ) );

                if ( const auto opened = GrantFileSystem::openExisting( fullPath( on_the_way ), false ) )
                {
                    folder = ToolGrantDetail::HeldHandle( *opened );

                    break;
                }

                if ( next == base )
                {
                    throw std::runtime_error( std::format( "no folder on the way to '{}' exists", path ) );
                }
            }

            if ( !GrantFileSystem::isFolder( folder.get() ) )
            {
                throw std::runtime_error( std::format( "'{}' lies under a file, not a folder", path ) );
            }

            requireWritable( folder.get(), path );

            for ( ; next + 1 < names.size(); ++next )
            {
                const std::filesystem::path name = ToolGrantDetail::pathFromUtf8( names[ next ] );
                std::optional<GrantFileSystem::NativeHandle> opened = GrantFileSystem::openChild( folder.get(), name, true, false );

                if ( !opened )
                {
                    if ( !create )
                    {
                        throw std::runtime_error( std::format( "there is no file '{}'", path ) );
                    }

                    requireMayCreate( folder.get(), name, path );
                    opened = GrantFileSystem::createChild( folder.get(), name, true );
                }

                folder = ToolGrantDetail::HeldHandle( *opened );
                requireWritable( folder.get(), path );
            }

            const std::filesystem::path name = ToolGrantDetail::pathFromUtf8( names.back() );
            std::optional<GrantFileSystem::NativeHandle> opened = GrantFileSystem::openChild( folder.get(), name, false, true );

            if ( !opened )
            {
                if ( !create )
                {
                    throw std::runtime_error( std::format( "there is no file '{}'", path ) );
                }

                requireMayCreate( folder.get(), name, path );
                opened = GrantFileSystem::createChild( folder.get(), name, false );
            }

            ToolGrantDetail::HeldHandle file( *opened );
            requireWritable( file.get(), path );
            requireOneName( file.get(), path );

            return GrantFile( file.release(), true );
        }

        /**
         * @brief What is at a path: a file, a folder, or nothing.
         *
         * @throws std::invalid_argument for a path in a form the grant refuses.
         * @throws std::runtime_error when something is there and lies outside every granted folder.
         */
        [[nodiscard]] std::optional<FolderEntry> find( std::string_view path ) const
        {
            requireFolders( path );

            const std::vector<std::string> names = ToolGrantDetail::pathNames( path );
            const auto opened = GrantFileSystem::openExisting( fullPath( names ), false );

            if ( !opened )
            {
                return std::nullopt;
            }

            const ToolGrantDetail::HeldHandle held( *opened );
            requireReadable( held.get(), path );

            const bool is_folder = GrantFileSystem::isFolder( held.get() );

            return FolderEntry{ names.empty() ? std::string( "." ) : names.back(), is_folder, false,
                is_folder ? 0 : GrantFileSystem::size( held.get() ) };
        }

        /**
         * @brief The names in a folder, an off-limits folder's left out.
         *
         * @throws std::invalid_argument for a path in a form the grant refuses.
         * @throws std::runtime_error when there is no folder there or it lies outside every granted folder.
         */
        [[nodiscard]] std::vector<FolderEntry> list( std::string_view path ) const
        {
            const ToolGrantDetail::HeldHandle folder = openChecked( path, true );

            return withoutOffLimits( folder.get(), GrantFileSystem::list( folder.get() ) );
        }

        /**
         * @brief Every name under a folder, each with its path relative to it, folders entered as visit allows.
         *
         * A folder is entered through its own handle and only when its final path lies within a granted folder; a
         * link or junction leading outside is not entered, and nor is a folder that cannot be opened or listed. An
         * off-limits folder, and a link to one, is passed over as if it were not there.
         * Files are only listed: opening one is openFile's, with its own check.
         *
         * @return How many folders were not entered because they lead outside or could not be opened or listed.
         * @throws std::invalid_argument for a path in a form the grant refuses.
         * @throws std::runtime_error when there is no folder at the path or it lies outside every granted folder.
         */
        std::size_t walk( std::string_view path, const Visit& visit ) const
        {
            const ToolGrantDetail::HeldHandle folder = openChecked( path, true );
            std::size_t not_entered = 0;

            walkFolder( folder.get(), GrantFileSystem::list( folder.get() ), {}, visit, not_entered );

            return not_entered;
        }

        /**
         * @brief The transport a tool fetches through: each connection it makes is to a public address, or refused.
         *
         * @throws std::runtime_error when the grant has no network.
         */
        [[nodiscard]] std::shared_ptr<const Mila::Networking::IHttpTransport> transport() const
        {
            if ( !network_ )
            {
                throw GrantRefusal( "this tool was granted no network" );
            }

            return network_;
        }

    private:

        static std::string shown( const std::filesystem::path& path )
        {
            const std::u8string text = path.u8string();

            return std::string( text.begin(), text.end() );
        }

        /// A folder named by the application, made absolute, and the final path its open handle reports.
        static std::filesystem::path folderFinalPath( std::filesystem::path& folder )
        {
            if ( !GrantFileSystem::kEnforcesFolders )
            {
                throw std::invalid_argument( "a grant of folders is not enforced on this platform" );
            }

            folder = std::filesystem::absolute( folder ).lexically_normal();

            const auto opened = GrantFileSystem::openExisting( folder, false );

            if ( !opened )
            {
                throw std::invalid_argument( std::format( "'{}' does not exist", shown( folder ) ) );
            }

            const ToolGrantDetail::HeldHandle held( *opened );

            if ( !GrantFileSystem::isFolder( held.get() ) )
            {
                throw std::invalid_argument( std::format( "'{}' is not a folder", shown( folder ) ) );
            }

            // In the names the volume stores, so a file reached in another case on a volume that ignores it is found
            // inside (ToolCalling.md 3.4, Case); where a folder on the way cannot be listed, as the final path reports.
            try
            {
                return GrantFileSystem::onDiskPath( held.get() );
            }
            catch ( const std::runtime_error& )
            {
                return GrantFileSystem::finalPath( held.get() );
            }
        }

        /// An off-limits folder's final path, once it is known to lie directly inside every granted folder that holds it.
        std::filesystem::path offLimitsFinalPath( std::filesystem::path& folder ) const
        {
            std::filesystem::path final_path = folderFinalPath( folder );
            bool held = false;

            for ( const std::filesystem::path& granted : final_paths_ )
            {
                if ( !isWithin( final_path, granted ) )
                {
                    continue;
                }

                held = final_path != granted && isWithin( granted, final_path.parent_path() );

                if ( !held )
                {
                    break;
                }
            }

            if ( !held )
            {
                throw std::invalid_argument( std::format(
                    "'{}' cannot be off limits: it must lie directly inside a granted folder", shown( folder ) ) );
            }

            return final_path;
        }

        bool isOffLimits( const std::filesystem::path& final_path ) const
        {
            return std::ranges::any_of( off_limits_final_paths_, [&final_path]( const std::filesystem::path& folder )
                {
                    return isWithin( final_path, folder );
                } );
        }

        /**
         * Whether an open file or folder is an off-limits folder or lies in one. The reported path decides unless it could
         * be an off-limits folder's in another case, which a volume that ignores case reports as it was asked for on
         * Linux: the stored names then decide, and what they cannot be read for is refused.
         */
        bool isOffLimits( GrantFileSystem::NativeHandle handle ) const
        {
            if ( off_limits_final_paths_.empty() )
            {
                return false;
            }

            const std::filesystem::path reported = GrantFileSystem::finalPath( handle );

            if ( isOffLimits( reported ) )
            {
                return true;
            }

            if ( std::ranges::none_of( off_limits_final_paths_, [&reported]( const std::filesystem::path& folder )
                {
                    return mayBeWithin( reported, folder );
                } ) )
            {
                return false;
            }

            try
            {
                return isOffLimits( GrantFileSystem::onDiskPath( handle ) );
            }
            catch ( const std::runtime_error& )
            {
                return true;
            }
        }

        void requireNotOffLimits( GrantFileSystem::NativeHandle handle, std::string_view path ) const
        {
            if ( isOffLimits( handle ) )
            {
                throw offLimitsRefusal( path );
            }
        }

        /// Refuses to make an off-limits folder's name again, should it have been removed since the grant was made.
        void requireMayCreate( GrantFileSystem::NativeHandle folder, const std::filesystem::path& name, std::string_view path ) const
        {
            if ( !off_limits_final_paths_.empty() && isOffLimits( GrantFileSystem::finalPath( folder ) / name ) )
            {
                throw offLimitsRefusal( path );
            }
        }

        static std::runtime_error offLimitsRefusal( std::string_view path )
        {
            return std::runtime_error( std::format( "'{}' is off limits: the application keeps that folder for itself", path ) );
        }

        /// Whether a name is git's own, in any case, since a volume that ignores case gives the same folder by each.
        static bool isGitName( std::string_view name ) noexcept
        {
            return name.size() == 4 && name[ 0 ] == '.' && ( name[ 1 ] == 'g' || name[ 1 ] == 'G' )
                && ( name[ 2 ] == 'i' || name[ 2 ] == 'I' ) && ( name[ 3 ] == 't' || name[ 3 ] == 'T' );
        }

        /// Whether a path has git's own name in it, after its first @p skipped names.
        static bool hasGitName( const std::filesystem::path& path, std::ptrdiff_t skipped )
        {
            for ( const std::filesystem::path& part : path )
            {
                if ( skipped > 0 )
                {
                    --skipped;

                    continue;
                }

                const std::u8string name = part.u8string();

                if ( isGitName( std::string_view( reinterpret_cast<const char*>( name.data() ), name.size() ) ) )
                {
                    return true;
                }
            }

            return false;
        }

        static std::runtime_error gitRefusal( std::string_view path )
        {
            return std::runtime_error( std::format(
                "'{}' is git's own, which no file tool changes: only git itself may, run as a command", path ) );
        }

        /**
         * Refuses a write asked for through the name `.git`, before anything is opened or made, so a `.git` that is not
         * there is not made and one that is a link is not followed. A full path to a granted folder that itself lies
         * under a `.git` names it on the way in, so there the path the file has decides (requireNotGits).
         */
        void requireNoGitName( const std::vector<std::string>& names, bool full, std::string_view path ) const
        {
            if ( full && std::ranges::any_of( final_paths_, []( const std::filesystem::path& folder ) { return hasGitName( folder, 0 ); } ) )
            {
                return;
            }

            if ( std::ranges::any_of( names, []( const std::string& name ) { return isGitName( name ); } ) )
            {
                throw gitRefusal( path );
            }
        }

        /// Refuses an open file or folder that is git's own or lies under it, by the path it has whatever name opened it.
        void requireNotGits( GrantFileSystem::NativeHandle handle, std::string_view path ) const
        {
            const auto outsideGit = [this]( const std::filesystem::path& final_path )
                {
                    for ( std::size_t index = 0; index < folders_.size(); ++index )
                    {
                        const std::filesystem::path& folder = final_paths_[ index ];

                        if ( folders_[ index ].access == FolderAccess::ReadWrite && isWithin( final_path, folder )
                            && !hasGitName( final_path, std::distance( folder.begin(), folder.end() ) ) )
                        {
                            return true;
                        }
                    }

                    return false;
                };

            // As holdersOf: the stored names are read only for what would otherwise be refused.
            if ( !outsideGit( GrantFileSystem::finalPath( handle ) ) && !outsideGit( GrantFileSystem::onDiskPath( handle ) ) )
            {
                throw gitRefusal( path );
            }
        }

        std::vector<FolderEntry> withoutOffLimits( GrantFileSystem::NativeHandle folder, std::vector<FolderEntry> entries ) const
        {
            if ( off_limits_final_paths_.empty() )
            {
                return entries;
            }

            std::filesystem::path stored;

            try
            {
                stored = GrantFileSystem::onDiskPath( folder );
            }
            catch ( const std::runtime_error& )
            {
                stored = GrantFileSystem::finalPath( folder );
            }

            std::erase_if( entries, [ this, &stored ]( const FolderEntry& entry )
                {
                    return isOffLimits( stored / ToolGrantDetail::pathFromUtf8( entry.name ) );
                } );

            return entries;
        }

        void requireFolders( std::string_view path ) const
        {
            if ( folders_.empty() )
            {
                throw GrantRefusal( std::format( "this tool was granted no folder, so it cannot open '{}'", path ) );
            }
        }

        /// A full path as named, or a relative one read against the first folder's final path.
        std::filesystem::path fullPath( const std::vector<std::string>& names ) const
        {
            std::filesystem::path full;
            std::size_t first = 0;

            if ( !names.empty() && ToolGrantDetail::isRoot( names.front() ) )
            {
                full = GrantFileSystem::rootPath( names.front() );
                first = 1;
            }
            else
            {
                full = final_paths_.front();
            }

            for ( std::size_t index = first; index < names.size(); ++index )
            {
                full /= ToolGrantDetail::pathFromUtf8( names[ index ] );
            }

            return full;
        }

        /// Whether a final path is a folder's own, or lies under it -- never merely shares its first characters.
        static bool isWithin( const std::filesystem::path& path, const std::filesystem::path& folder )
        {
            const auto& text = path.native();
            const auto& root = folder.native();
            constexpr auto separator = std::filesystem::path::preferred_separator;

            if ( !text.starts_with( root ) )
            {
                return false;
            }

            return text.size() == root.size() || ( !root.empty() && root.back() == separator ) || text[ root.size() ] == separator;
        }

        /**
         * Whether a path could lie within a folder on a volume that ignores case. A letter outside ASCII at the first
         * difference says that it could, since which of those a volume holds equal is the volume's own.
         */
        static bool mayBeWithin( const std::filesystem::path& path, const std::filesystem::path& folder )
        {
            using Character = std::filesystem::path::value_type;

            const auto& text = path.native();
            const auto& root = folder.native();
            const auto outside_ascii = []( Character character ) { return static_cast<std::make_unsigned_t<Character>>( character ) > 127; };
            const auto lower = []( Character character )
                {
                    return character >= 'A' && character <= 'Z' ? static_cast<Character>( character - 'A' + 'a' ) : character;
                };

            for ( std::size_t index = 0; index < root.size(); ++index )
            {
                if ( index == text.size() )
                {
                    return outside_ascii( root[ index ] );
                }

                if ( text[ index ] == root[ index ] )
                {
                    continue;
                }

                if ( outside_ascii( text[ index ] ) || outside_ascii( root[ index ] ) )
                {
                    return true;
                }

                if ( lower( text[ index ] ) != lower( root[ index ] ) )
                {
                    return false;
                }
            }

            return text.size() == root.size() || text[ root.size() ] == std::filesystem::path::preferred_separator
                || outside_ascii( text[ root.size() ] );
        }

        /// Whether a granted folder holds the path, and whether one granted read-write does.
        std::pair<bool, bool> holders( const std::filesystem::path& final_path ) const
        {
            bool readable = false;
            bool writable = false;

            for ( std::size_t index = 0; index < folders_.size(); ++index )
            {
                if ( isWithin( final_path, final_paths_[ index ] ) )
                {
                    readable = true;
                    writable = writable || folders_[ index ].access == FolderAccess::ReadWrite;
                }
            }

            return { readable, writable };
        }

        /**
         * Whether a granted folder holds an open file or folder, and whether one granted read-write does: by the path
         * the operating system reports and, where that is not enough, by the path in the names the volume stores,
         * which differ only in case on a volume that ignores it (Linux; ToolCalling.md 3.4, Case). Equal names lead to
         * the same folders either way, so the reported path is never wrongly let in, and the stored names, which cost
         * a listing per folder, are read only for what would otherwise be refused.
         */
        std::pair<bool, bool> holdersOf( GrantFileSystem::NativeHandle handle, bool write ) const
        {
            const auto reported = holders( GrantFileSystem::finalPath( handle ) );

            if ( reported.first && ( reported.second || !write ) )
            {
                return reported;
            }

            std::filesystem::path stored;

            try
            {
                stored = GrantFileSystem::onDiskPath( handle );
            }
            catch ( const std::runtime_error& )
            {
                return reported;
            }

            const auto by_stored_names = holders( stored );

            return { reported.first || by_stored_names.first, reported.second || by_stored_names.second };
        }

        void requireReadable( GrantFileSystem::NativeHandle handle, std::string_view path ) const
        {
            if ( !holdersOf( handle, false ).first )
            {
                throw std::runtime_error( std::format( "'{}' lies outside the folders this tool was granted", path ) );
            }

            requireNotOffLimits( handle, path );
        }

        void requireWritable( GrantFileSystem::NativeHandle handle, std::string_view path ) const
        {
            const auto [readable, writable] = holdersOf( handle, true );

            if ( !readable )
            {
                throw std::runtime_error( std::format( "'{}' lies outside the folders this tool was granted", path ) );
            }

            if ( !writable )
            {
                throw std::runtime_error( std::format( "'{}' lies in a folder this tool was granted only to read", path ) );
            }

            requireNotOffLimits( handle, path );
            requireNotGits( handle, path );
        }

        static void requireOneName( GrantFileSystem::NativeHandle handle, std::string_view path )
        {
            if ( GrantFileSystem::linkCount( handle ) > 1 )
            {
                throw std::runtime_error( std::format(
                    "'{}' has more than one name on disk (a hard link), so where it lies cannot be told", path ) );
            }
        }

        /// Opens an existing file or folder by its path and checks it is inside, and is what was asked for.
        ToolGrantDetail::HeldHandle openChecked( std::string_view path, bool as_folder ) const
        {
            requireFolders( path );

            const std::vector<std::string> names = ToolGrantDetail::pathNames( path );
            const auto opened = GrantFileSystem::openExisting( fullPath( names ), false );

            if ( !opened )
            {
                throw std::runtime_error( std::format( "there is no {} '{}'", as_folder ? "folder" : "file", path ) );
            }

            ToolGrantDetail::HeldHandle held( *opened );
            requireReadable( held.get(), path );

            const bool is_folder = GrantFileSystem::isFolder( held.get() );

            if ( as_folder && !is_folder )
            {
                throw std::runtime_error( std::format( "'{}' is a file, not a folder", path ) );
            }

            if ( !as_folder && is_folder )
            {
                throw std::runtime_error( std::format( "'{}' is a folder, not a file", path ) );
            }

            if ( !as_folder )
            {
                requireOneName( held.get(), path );
            }

            return held;
        }

        /// @return False when a visit ended the walk.
        bool walkFolder( GrantFileSystem::NativeHandle folder, const std::vector<FolderEntry>& entries,
            const std::string& relative, const Visit& visit, std::size_t& not_entered ) const
        {
            for ( const FolderEntry& entry : entries )
            {
                const std::string path = relative.empty() ? entry.name : relative + "/" + entry.name;

                if ( !entry.is_folder )
                {
                    if ( !visit( path, entry ) )
                    {
                        return false;
                    }

                    continue;
                }

                ToolGrantDetail::HeldHandle child;
                std::vector<FolderEntry> child_entries;

                // A folder that cannot be opened or listed is passed over, as one leading outside is.
                try
                {
                    const auto opened = GrantFileSystem::openChild( folder, ToolGrantDetail::pathFromUtf8( entry.name ), true, false );

                    if ( !opened )
                    {
                        ++not_entered;

                        continue;
                    }

                    child = ToolGrantDetail::HeldHandle( *opened );

                    if ( !holdersOf( child.get(), false ).first )
                    {
                        ++not_entered;

                        continue;
                    }

                    if ( isOffLimits( child.get() ) )
                    {
                        continue;
                    }

                    child_entries = GrantFileSystem::list( child.get() );
                }
                catch ( const std::runtime_error& )
                {
                    ++not_entered;

                    continue;
                }

                if ( visit( path, entry ) && !walkFolder( child.get(), child_entries, path, visit, not_entered ) )
                {
                    return false;
                }
            }

            return true;
        }

        std::vector<GrantFolder> folders_;

        // Each folder's own final path, taken when the grant was made, in the same order.
        std::vector<std::filesystem::path> final_paths_;

        std::shared_ptr<const Mila::Networking::IHttpTransport> network_;

        // Each off-limits folder's own final path, held for every tool.
        std::vector<std::filesystem::path> off_limits_final_paths_;

        // Given only to a tool that runs programs, as the program folders are.
        std::shared_ptr<const ProgramContainer> container_;
        std::vector<std::filesystem::path> program_final_paths_;
        std::vector<std::string> program_environment_;
        std::filesystem::path program_home_;
        std::filesystem::path program_home_final_path_;

        std::optional<ResultRoom> result_room_;
    };
}
