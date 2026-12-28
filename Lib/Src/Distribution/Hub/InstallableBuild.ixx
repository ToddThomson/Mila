/**
 * @file InstallableBuild.ixx
 * @brief The newest build of a published model that this Mila can read.
 *
 * See Specifications/Distribution/ModelDistribution.md, *Newer weights, older Mila*.
 */

export module Distribution.InstallableBuild;

import std;
import Distribution.ModelCoordinate;
import Distribution.ModelManifest;
import Distribution.ModelHub;
import Mila.Version;

namespace Mila::Distribution
{
    /**
     * @brief One build of a published model: the commit it is at, and its manifest there.
     */
    export struct InstallableBuild
    {
        ModelCoordinate coordinate;
        ModelManifest manifest;
    };

    /**
     * @brief The build a pull installs: the one asked for, or an older one when that needs a newer Mila.
     *
     * A publisher tags the build a republish replaces `mila-<major>.<minor>`, after that build's own minimum, before
     * the repository's main branch raises it. So when main needs a newer Mila, the newest tagged build this Mila
     * satisfies is the answer, at the commit its tag names. A revision asked for by name is that one or a refusal.
     *
     * The answer's coordinate names a commit, never a branch, so its manifest and its files are one build's even when
     * another is published while they arrive.
     *
     * @throws std::runtime_error when the manifest is malformed, or when no build there is one this Mila can read.
     */
    export InstallableBuild findInstallableBuild( const IModelHub& hub, const ModelCoordinate& coordinate )
    {
        const std::string source = coordinate.toString();
        ModelCoordinate resolved = coordinate;
        resolved.revision = hub.resolveRevision( coordinate );
        ModelManifest manifest = parseModelManifest( hub.fetchManifest( resolved ), source );

        if ( !needsNewerMila( manifest, source ) )
        {
            return { std::move( resolved ), std::move( manifest ) };
        }

        if ( coordinate.revision == ModelCoordinate{}.revision )
        {
            struct TaggedBuild
            {
                std::pair<int, int> version;
                std::string commit;
            };

            const Version current = getAPIVersion();
            const std::pair<int, int> this_version( current.getMajor(), current.getMinor() );
            std::vector<HubTag> tags;

            try
            {
                tags = hub.listTags( coordinate );
            }
            catch ( const std::exception& )
            {
                // With no tags to read the answer is main's own refusal, which says what the person can do.
            }

            std::vector<TaggedBuild> readable;

            for ( const HubTag& tag : tags )
            {
                constexpr std::string_view kPrefix = "mila-";
                int major = 0;
                int minor = 0;
                int patch = 0;

                if ( !tag.name.starts_with( kPrefix ) || tag.commit.empty()
                    || !parseVersion( std::string_view( tag.name ).substr( kPrefix.size() ), major, minor, patch ) )
                {
                    continue;
                }

                if ( const std::pair<int, int> version( major, minor ); version <= this_version )
                {
                    readable.push_back( { version, tag.commit } );
                }
            }

            std::ranges::sort( readable, std::ranges::greater{}, &TaggedBuild::version );

            for ( const TaggedBuild& build : readable )
            {
                ModelCoordinate tagged = coordinate;
                tagged.revision = build.commit;
                ModelManifest older = parseModelManifest( hub.fetchManifest( tagged ), tagged.toString() );

                // A tag names no patch version, so a build may still ask for a later patch than this one.
                if ( !needsNewerMila( older, tagged.toString() ) )
                {
                    return { std::move( tagged ), std::move( older ) };
                }
            }
        }

        requireCompatibleMilaVersion( manifest, source );

        return { coordinate, std::move( manifest ) };
    }
}
