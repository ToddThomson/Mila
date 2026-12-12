/**
 * @file ProjectApp.cpp
 * @brief Reading a project's `App/`.
 */

module Assistant.ProjectApp;

import std;
import nlohmann.json;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    nlohmann::json readProjectApp( const std::filesystem::path& root )
    {
        const std::filesystem::path folder = root / "App";
        const std::filesystem::path document = folder / "app.html";
        std::error_code error;

        if ( !std::filesystem::is_regular_file( document, error ) || std::filesystem::file_size( document, error ) > kLargestAppDocument || error )
        {
            return nullptr;
        }

        std::ifstream stream( document, std::ios::binary );

        if ( !stream )
        {
            return nullptr;
        }

        const std::string html( std::istreambuf_iterator<char>( stream ), {} );
        const nlohmann::json about = readStoreObject( folder / "app.json" ).value_or( nlohmann::json::object() );
        const std::u8string folder_name = root.filename().u8string();
        const nlohmann::json name = about.value( "name", nlohmann::json( nullptr ) );
        const nlohmann::json kit = about.value( "kit", nlohmann::json( nullptr ) );

        return { { "name", name.is_string() && !name.get<std::string>().empty() ? name : nlohmann::json( std::string( folder_name.begin(), folder_name.end() ) ) },
            { "html", html }, { "kit", kit.is_number_integer() ? kit : nlohmann::json( nullptr ) } };
    }
}
