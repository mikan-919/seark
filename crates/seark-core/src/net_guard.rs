// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strict global unicast SSRF guard, approved socket addresses, SNI host
//! validation, and Kani P5 proofs.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

/// Errors produced when validating outbound network targets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetGuardError {
    DisallowedPort(u16),
    DisallowedIp(IpAddr),
    EmptyResolution,
    InvalidHost(&'static str),
    IpLiteralHostNotAllowed,
}

impl fmt::Display for NetGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DisallowedPort(p) => write!(f, "disallowed port: {p}"),
            Self::DisallowedIp(ip) => write!(f, "disallowed non-global IP: {ip}"),
            Self::EmptyResolution => write!(f, "DNS resolution returned no addresses"),
            Self::InvalidHost(msg) => write!(f, "invalid host: {msg}"),
            Self::IpLiteralHostNotAllowed => write!(f, "IP literal host is not allowed"),
        }
    }
}

impl std::error::Error for NetGuardError {}

/// Returns `true` iff `v4` is a strictly global unicast IPv4 address.
#[inline]
pub const fn is_global_unicast_v4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    let a = o[0];
    let b = o[1];
    let c = o[2];

    if a == 0 || a == 10 || a == 127 || a >= 224 {
        return false;
    }
    if a == 100 && (b & 0xc0) == 64 {
        return false;
    }
    if a == 169 && b == 254 {
        return false;
    }
    if a == 172 && (b & 0xf0) == 16 {
        return false;
    }
    if a == 192 && b == 0 && (c == 0 || c == 2) {
        return false;
    }
    if a == 192 && b == 168 {
        return false;
    }
    if a == 198 && (b == 18 || b == 19) {
        return false;
    }
    if a == 198 && b == 51 && c == 100 {
        return false;
    }
    if a == 203 && b == 0 && c == 113 {
        return false;
    }
    true
}

/// Returns `true` iff `v6` is a strictly global unicast IPv6 address.
#[inline]
pub const fn is_global_unicast_v6(v6: Ipv6Addr) -> bool {
    let s = v6.segments();

    if s[0] == 0
        && s[1] == 0
        && s[2] == 0
        && s[3] == 0
        && s[4] == 0
        && s[5] == 0
        && s[6] == 0
        && (s[7] == 0 || s[7] == 1)
    {
        return false;
    }

    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0xffff {
        let embedded = Ipv4Addr::from_bits(((s[6] as u32) << 16) | (s[7] as u32));
        return is_global_unicast_v4(embedded);
    }

    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        return false;
    }

    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0xffff && s[5] == 0 {
        let embedded = Ipv4Addr::from_bits(((s[6] as u32) << 16) | (s[7] as u32));
        return is_global_unicast_v4(embedded);
    }

    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        let embedded = Ipv4Addr::from_bits(((s[6] as u32) << 16) | (s[7] as u32));
        return is_global_unicast_v4(embedded);
    }

    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001 {
        let embedded = Ipv4Addr::from_bits(((s[6] as u32) << 16) | (s[7] as u32));
        return is_global_unicast_v4(embedded);
    }

    if s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0 {
        return false;
    }

    if s[0] == 0x2001 && s[1] == 0x0db8 {
        return false;
    }

    if s[0] == 0x2001 && s[1] == 0x0002 && s[2] == 0 {
        return false;
    }

    if (s[0] & 0xfe00) == 0xfc00 {
        return false;
    }

    if (s[0] & 0xffc0) == 0xfe80 {
        return false;
    }

    if (s[0] & 0xff00) == 0xff00 {
        return false;
    }

    true
}

/// Strict global unicast predicate for IPv4 or IPv6 addresses.
#[inline]
pub const fn is_global_unicast_strict(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_global_unicast_v4(v4),
        IpAddr::V6(v6) => is_global_unicast_v6(v6),
    }
}

/// Proof-carrying socket address verified to be global unicast on port 80 or 443.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ApprovedAddr {
    ip: IpAddr,
    port: u16,
}

impl ApprovedAddr {
    #[inline]
    pub const fn try_new(ip: IpAddr, port: u16) -> Result<Self, NetGuardError> {
        if port != 80 && port != 443 {
            return Err(NetGuardError::DisallowedPort(port));
        }
        if !is_global_unicast_strict(ip) {
            return Err(NetGuardError::DisallowedIp(ip));
        }
        Ok(Self { ip, port })
    }

    #[inline]
    pub const fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.ip, self.port)
    }

    #[inline]
    pub const fn ip(&self) -> IpAddr {
        self.ip
    }

    #[inline]
    pub const fn port(&self) -> u16 {
        self.port
    }
}

/// Approves a resolved IP set iff it is non-empty and **every** address passes `ApprovedAddr::try_new`.
pub fn approve_all_resolved_ips(
    ips: &[IpAddr],
    port: u16,
) -> Result<Vec<ApprovedAddr>, NetGuardError> {
    if ips.is_empty() {
        return Err(NetGuardError::EmptyResolution);
    }
    let mut approved = Vec::with_capacity(ips.len());
    for &ip in ips {
        approved.push(ApprovedAddr::try_new(ip, port)?);
    }
    Ok(approved)
}

/// Normalized, validated DNS hostname separated from the resolved IP for TLS SNI.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VerifiedHost {
    host: String,
}

impl VerifiedHost {
    pub fn try_new(raw: &str) -> Result<Self, NetGuardError> {
        if raw.is_empty() {
            return Err(NetGuardError::InvalidHost("empty host"));
        }
        if !raw.is_ascii() {
            return Err(NetGuardError::InvalidHost("non-ASCII host"));
        }
        let lower = raw.to_ascii_lowercase();
        let trimmed = lower.strip_suffix('.').unwrap_or(&lower);
        if trimmed.is_empty() {
            return Err(NetGuardError::InvalidHost("empty host after stripping dot"));
        }
        if trimmed.len() > 253 {
            return Err(NetGuardError::InvalidHost("host exceeds 253 bytes"));
        }
        if trimmed.parse::<Ipv4Addr>().is_ok() || trimmed.parse::<Ipv6Addr>().is_ok() {
            return Err(NetGuardError::IpLiteralHostNotAllowed);
        }
        if trimmed.starts_with('[') || trimmed.ends_with(']') {
            return Err(NetGuardError::IpLiteralHostNotAllowed);
        }

        for label in trimmed.split('.') {
            if label.is_empty() {
                return Err(NetGuardError::InvalidHost("empty DNS label"));
            }
            if label.len() > 63 {
                return Err(NetGuardError::InvalidHost("DNS label exceeds 63 bytes"));
            }
            if label.starts_with('-') || label.ends_with('-') {
                return Err(NetGuardError::InvalidHost(
                    "DNS label cannot start or end with hyphen",
                ));
            }
            if !label
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            {
                return Err(NetGuardError::InvalidHost("non-LDH character in DNS label"));
            }
        }

        Ok(Self {
            host: trimmed.to_string(),
        })
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        &self.host
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn prove_p5_ipv4_and_mapped_ipv6_never_bypass() {
        let bits: u32 = kani::any();
        let v4 = Ipv4Addr::from_bits(bits);
        let mapped = v4.to_ipv6_mapped();

        let r4 = ApprovedAddr::try_new(IpAddr::V4(v4), 443);
        let r6 = ApprovedAddr::try_new(IpAddr::V6(mapped), 443);
        assert_eq!(r4.is_ok(), r6.is_ok());

        let o = v4.octets();
        let is_disallowed = o[0] == 0
            || o[0] == 10
            || (o[0] == 100 && (o[1] & 0xc0) == 64)
            || o[0] == 127
            || (o[0] == 169 && o[1] == 254)
            || (o[0] == 172 && (o[1] & 0xf0) == 16)
            || (o[0] == 192 && o[1] == 0 && (o[2] == 0 || o[2] == 2))
            || (o[0] == 192 && o[1] == 168)
            || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
            || (o[0] == 198 && o[1] == 51 && o[2] == 100)
            || (o[0] == 203 && o[1] == 0 && o[2] == 113)
            || o[0] >= 224;
        if is_disallowed {
            assert!(r4.is_err());
            assert!(r6.is_err());
        } else {
            assert!(r4.is_ok());
            assert!(r6.is_ok());
        }
    }

    #[kani::proof]
    fn prove_p5_full_ipv6_128bit_space() {
        let bits: u128 = kani::any();
        let v6 = Ipv6Addr::from_bits(bits);
        let s = v6.segments();
        let ok = is_global_unicast_v6(v6);

        let is_unspec_or_loop = s[0] == 0
            && s[1] == 0
            && s[2] == 0
            && s[3] == 0
            && s[4] == 0
            && s[5] == 0
            && s[6] == 0
            && (s[7] == 0 || s[7] == 1);
        if is_unspec_or_loop
            || (s[0] & 0xfe00) == 0xfc00
            || (s[0] & 0xffc0) == 0xfe80
            || (s[0] & 0xff00) == 0xff00
            || (s[0] == 0x2001 && s[1] == 0x0db8)
            || (s[0] == 0x2001 && s[1] == 0x0002 && s[2] == 0)
            || (s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0)
        {
            assert!(!ok);
        }

        let is_mapped =
            s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0xffff;
        let is_nat64_wk =
            s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0;
        let is_nat64_local = s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001;
        if is_mapped || is_nat64_wk || is_nat64_local {
            let embedded = Ipv4Addr::from_bits(((s[6] as u32) << 16) | (s[7] as u32));
            assert_eq!(ok, is_global_unicast_v4(embedded));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipv4_ranges_blocked_and_public_allowed() {
        let blocked = [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "100.127.255.254",
            "127.0.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.0.1",
            "192.0.2.1",
            "192.168.1.1",
            "198.18.0.1",
            "198.19.255.255",
            "198.51.100.1",
            "203.0.113.1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
        ];
        for s in blocked {
            let v4: Ipv4Addr = s.parse().unwrap();
            assert!(!is_global_unicast_v4(v4), "expected {s} blocked");
            assert!(
                !is_global_unicast_v6(v4.to_ipv6_mapped()),
                "expected ::ffff:{s} blocked"
            );
        }

        let allowed = [
            "1.1.1.1",
            "8.8.8.8",
            "100.63.255.255",
            "172.32.0.1",
            "192.0.3.1",
        ];
        for s in allowed {
            let v4: Ipv4Addr = s.parse().unwrap();
            assert!(is_global_unicast_v4(v4), "expected {s} allowed");
            assert!(
                is_global_unicast_v6(v4.to_ipv6_mapped()),
                "expected ::ffff:{s} allowed"
            );
        }
    }

    #[test]
    fn ipv6_ranges_blocked() {
        let blocked = [
            "::",
            "::1",
            "::1.1.1.1",
            "::ffff:127.0.0.1",
            "::ffff:0:10.0.0.1",
            "64:ff9b::169.254.169.254",
            "64:ff9b:1::192.168.1.1",
            "100::1",
            "2001:db8::1",
            "2001:2::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
        ];
        for s in blocked {
            let v6: Ipv6Addr = s.parse().unwrap();
            assert!(!is_global_unicast_v6(v6), "expected {s} blocked");
        }
        let pub_v6: Ipv6Addr = "2606:4700:4700::1111".parse().unwrap();
        assert!(is_global_unicast_v6(pub_v6));
    }

    #[test]
    fn approved_addr_and_dns_rebinding_guard() {
        let pub_ip: IpAddr = "1.1.1.1".parse().unwrap();
        let priv_ip: IpAddr = "10.0.0.5".parse().unwrap();
        assert!(ApprovedAddr::try_new(pub_ip, 443).is_ok());
        assert!(ApprovedAddr::try_new(pub_ip, 80).is_ok());
        assert_eq!(
            ApprovedAddr::try_new(pub_ip, 8080),
            Err(NetGuardError::DisallowedPort(8080))
        );
        assert_eq!(
            approve_all_resolved_ips(&[], 443),
            Err(NetGuardError::EmptyResolution)
        );
        assert_eq!(
            approve_all_resolved_ips(&[pub_ip, priv_ip], 443),
            Err(NetGuardError::DisallowedIp(priv_ip))
        );
        assert_eq!(approve_all_resolved_ips(&[pub_ip], 443).unwrap().len(), 1);
    }

    #[test]
    fn verified_host_rules() {
        assert_eq!(
            VerifiedHost::try_new("Example.COM.").unwrap().as_str(),
            "example.com"
        );
        assert_eq!(
            VerifiedHost::try_new("1.1.1.1"),
            Err(NetGuardError::IpLiteralHostNotAllowed)
        );
        assert_eq!(
            VerifiedHost::try_new("::1"),
            Err(NetGuardError::IpLiteralHostNotAllowed)
        );
        assert!(VerifiedHost::try_new("-bad.example.com").is_err());
        assert!(VerifiedHost::try_new("bad-.example.com").is_err());
        assert!(VerifiedHost::try_new("a..b.com").is_err());
        assert!(VerifiedHost::try_new("").is_err());
    }
}
