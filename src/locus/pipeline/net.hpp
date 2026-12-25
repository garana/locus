#pragma once

// The pipeline's names for the TCP and address helpers of sys/net.hpp
// (R65): code that uses pipeline/ anyway (the pipeline, the router, the
// server, their tools and tests) calls them as pipeline::...; http/
// includes sys/net.hpp and calls sys::..., so it needs no pipeline/.
#include "locus/sys/net.hpp"

namespace locus::pipeline {

using sys::accept_one;
using sys::AddrFamily;
using sys::attach_allow_filter;
using sys::Cidr;
using sys::connect_result;
using sys::connect_to;
using sys::dial_start;
using sys::ip_allowed;
using sys::is_loopback_host;
using sys::listen_on;
using sys::parse_hostport;
using sys::peer_address;
using sys::set_keepalive;
using sys::set_recv_timeout;
using sys::set_user_timeout;
using sys::tcp_rtt;
using sys::TcpRtt;

}  // namespace locus::pipeline
