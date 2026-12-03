/**
 * @file PublicProxy.ixx
 * @brief An HTTP proxy on this machine's loopback address that connects only to the addresses its check allows, public
 *        ones by default: how a contained command reaches the network (ContainedPrograms.md 11.4).
 */

export module Networking.PublicProxy;

import std;
import Networking.PublicAddress;

namespace Mila::Networking
{
    /**
     * @brief A proxy for as long as it lives: a container lets a command reach its port and nothing else.
     *
     * It serves `CONNECT`, which every HTTPS client uses through a proxy, and plain HTTP requests in the absolute form.
     * It resolves each name itself and connects to an address it has checked, so a name that resolves differently the
     * second time reaches nothing unchecked. A request refused is answered 403 and kept in `refused`. Nothing it carries
     * over a tunnel is read or kept.
     */
    export class PublicProxy
    {
    public:

        using AddressCheck = std::function<bool( std::span<const std::uint8_t> )>;

        /**
         * @brief Listens on a port of 127.0.0.1 the system picks.
         *
         * @param allowed Whether an address may be connected to, 4 bytes for IPv4 or 16 for IPv6 in network order.
         * @throws std::runtime_error when the port cannot be opened.
         */
        explicit PublicProxy( AddressCheck allowed = isPublicAddress );

        /// Closes every connection and waits for its threads; a name being looked up is waited for.
        ~PublicProxy();

        PublicProxy( const PublicProxy& ) = delete;
        PublicProxy& operator=( const PublicProxy& ) = delete;

        [[nodiscard]] unsigned short port() const noexcept;

        /// Each host refused so far for having no address that may be connected to, once, as the request wrote it.
        [[nodiscard]] std::vector<std::string> refused() const;

    private:

        struct State;

        std::unique_ptr<State> state_;
    };
}
