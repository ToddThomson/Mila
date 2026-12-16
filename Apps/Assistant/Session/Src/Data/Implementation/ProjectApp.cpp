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
    namespace
    {
        /// `app.json`'s name, or the project's folder's when it names none.
        nlohmann::json appName( const std::filesystem::path& root, const nlohmann::json& about )
        {
            const std::u8string folder_name = root.filename().u8string();
            const nlohmann::json name = about.value( "name", nlohmann::json( nullptr ) );

            return name.is_string() && !name.get<std::string>().empty() ? name : nlohmann::json( std::string( folder_name.begin(), folder_name.end() ) );
        }
    }

    nlohmann::json projectAppName( const std::filesystem::path& root )
    {
        const std::filesystem::path folder = root / "App";
        std::error_code error;

        if ( !std::filesystem::is_regular_file( folder / "app.html", error ) || error )
        {
            return nullptr;
        }

        return appName( root, readStoreObject( folder / "app.json" ).value_or( nlohmann::json::object() ) );
    }

    nlohmann::json projectAppIcon( const std::filesystem::path& root )
    {
        const nlohmann::json about = readStoreObject( root / "App" / "app.json" ).value_or( nlohmann::json::object() );
        const nlohmann::json icon = about.value( "icon", nlohmann::json( nullptr ) );

        return icon.is_string() && std::ranges::find( kAppIcons, std::string_view( icon.get_ref<const std::string&>() ) ) != kAppIcons.end()
            ? icon : nlohmann::json( nullptr );
    }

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
        const nlohmann::json kit = about.value( "kit", nlohmann::json( nullptr ) );

        return { { "name", appName( root, about ) }, { "html", html }, { "kit", kit.is_number_integer() ? kit : nlohmann::json( nullptr ) } };
    }
}
