/**
 * @file ParallelFileReader.ixx
 * @brief Reads pieces of one file into memory with several threads.
 */

export module Serialization.ParallelFileReader;

import std;

namespace Mila::Dnn::Serialization
{
    /**
     * @brief Several threads reading one file, for a drive that serves many requests at once.
     *
     * One thread waits for each request before it makes the next, and an NVMe drive then runs at under half its rate.
     * The reads go through the operating system's file cache, so a file it already holds is read from memory.
     */
    export class ParallelFileReader
    {
    public:

        /// A piece of the file and where its bytes go.
        struct Piece
        {
            std::uint64_t offset{ 0 };
            void* destination{ nullptr };
            std::size_t bytes{ 0 };
        };

        /// @throws std::runtime_error if the file cannot be opened.
        explicit ParallelFileReader( const std::filesystem::path& path );
        ~ParallelFileReader();

        ParallelFileReader( const ParallelFileReader& ) = delete;
        ParallelFileReader& operator=( const ParallelFileReader& ) = delete;

        /**
         * @brief Read every piece, returning when all of their bytes are in place. One caller at a time.
         *
         * @throws std::runtime_error if a read fails or the file ends inside a piece. No read is running once it
         *         throws, and what the destinations then hold is unspecified.
         */
        void read( std::span<const Piece> pieces );

    private:

        static constexpr std::size_t kThreads = 4;
        static constexpr std::size_t kRequestBytes = std::size_t{ 8 } * 1024 * 1024;

        std::filesystem::path path_;

        // One for each thread on Windows, where the system runs a synchronous handle's reads one after another;
        // elsewhere the threads share one.
        std::vector<std::intptr_t> files_;
        std::vector<std::thread> threads_;

        std::mutex mutex_;
        std::condition_variable work_ready_;
        std::condition_variable work_done_;
        std::deque<Piece> requests_;
        std::size_t running_{ 0 };
        std::exception_ptr failure_;
        bool stopping_{ false };

        void run( std::intptr_t file );
        void readPiece( std::intptr_t file, const Piece& piece ) const;
        void stop() noexcept;
    };
}
