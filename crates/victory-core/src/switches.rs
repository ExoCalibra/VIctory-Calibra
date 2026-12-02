//! Three-tier runtime switch primitives and startup environment auditor.
//!
//! Provides a zero-dependency foundation for migrating raw `VICTORY_*`
//! environment lookups into typed configuration without breaking `VICTORY_AB`
//! (`victory-gpu`'s live Present-boundary A/B harness):
//!
//! 1. [`BootSwitch`] — immutable startup setting (enforces restart-only
//!    semantics at the type level for engine/RAGE allocations).
//! 2. [`LiveSwitch`] — atomic setting safe to update live at runtime.
//! 3. [`ExperimentBits`] — atomic 32-bit mask powering zero-restart `VICTORY_AB`
//!    phase sweeps.
//!
//! Also provides [`audit_env`] to detect ambiguous boolean values (such as
//! `""` or `"false"` that legacy `!= "0"` checks treated as `true`) and
//! known conflicting/degrading `VICTORY_*` flag combinations at startup.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Strict boolean parse result for `VICTORY_*` switches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmbiguousBool(pub String);

/// Parses an environment value strictly as a boolean:
/// - `1`, `true`, `on`, `yes` (ASCII case-insensitive, trimmed) -> `Ok(true)`
/// - `0`, `false`, `off`, `no` (ASCII case-insensitive, trimmed) -> `Ok(false)`
/// - anything else (including `""`, `"00"`) -> `Err(AmbiguousBool)`
pub fn parse_bool_strict(value: &OsStr) -> Result<bool, AmbiguousBool> {
    let lossy = value.to_string_lossy();
    let trimmed = lossy.trim();
    if trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("yes")
    {
        return Ok(true);
    }
    if trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("no")
    {
        return Ok(false);
    }
    Err(AmbiguousBool(lossy.into_owned()))
}

/// Tier 1: Immutable startup-only boolean switch (cannot be mutated mid-run).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootSwitch(bool);

impl BootSwitch {
    pub const fn new(value: bool) -> Self {
        Self(value)
    }

    #[inline]
    pub const fn get(self) -> bool {
        self.0
    }
}

/// Tier 2: Runtime-mutable boolean switch (safe live toggle, e.g. overlay/pacing).
#[derive(Debug)]
pub struct LiveSwitch(AtomicBool);

impl LiveSwitch {
    pub const fn new(initial: bool) -> Self {
        Self(AtomicBool::new(initial))
    }

    #[inline]
    pub fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set(&self, value: bool) {
        self.0.store(value, Ordering::Relaxed);
    }
}

/// Tier 3: Live 32-bit A/B experiment mask (`VICTORY_AB` / `VICTORY_BENCH_AB`).
#[derive(Debug)]
pub struct ExperimentBits(AtomicU32);

impl ExperimentBits {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    #[inline]
    pub fn bit(&self, index: u32) -> bool {
        index < 32 && ((self.0.load(Ordering::Relaxed) >> index) & 1 != 0)
    }

    #[inline]
    pub fn set_mask(&self, mask: u32) {
        self.0.store(mask, Ordering::Relaxed);
    }
}

impl Default for ExperimentBits {
    fn default() -> Self {
        Self::new()
    }
}

///Known boolean-only switches where `"false"` or `"off"` in user configs used
/// to silently evaluate as ON under legacy `!= "0"` checks.
const BOOLEAN_SWITCHES: &[&str] = &[
    "VICTORY_HW_RT",
    "VICTORY_PLACED_FILLS",
    "VICTORY_DLSS",
    "VICTORY_FRAMEGEN",
    "VICTORY_FSR_FRAMEGEN",
    "VICTORY_WC_BAR",
    "VICTORY_WC_NO_BACK",
    "VICTORY_GPU_OWNED",
    "VICTORY_CARD_METER",
    "VICTORY_INDIRECT_MERGE",
    "VICTORY_SLOT_EVICT",
    "VICTORY_SLOT_EVICT_ASIDE",
    "VICTORY_POOL_MOVE",
    "VICTORY_LAZY_NARROW",
    "VICTORY_DEFER_LIST_RECYCLE",
    "VICTORY_HDR",
];

/// Audits `VICTORY_*` environment variables and returns human-readable startup
/// warnings for ambiguous boolean strings, silent performance traps, or VRAM
/// budget oversubscription.
pub fn audit_env_pairs<'a>(
    vars: impl IntoIterator<Item = (&'a str, &'a OsStr)>,
) -> Vec<String> {
    let mut map = std::collections::BTreeMap::<&str, &OsStr>::new();
    for (k, v) in vars {
        if k.starts_with("VICTORY_") {
            map.insert(k, v);
        }
    }
    let mut warnings = Vec::new();

    for &name in BOOLEAN_SWITCHES {
        if let Some(&val) = map.get(name) {
            match parse_bool_strict(val) {
                Ok(false) if val != "0" => {
                    warnings.push(format!(
                        "{name}={:?}: legacy `!= \"0\"` switches treat non-\"0\" text as ON; use `{name}=0` to disable reliably",
                        val.to_string_lossy()
                    ));
                }
                Err(AmbiguousBool(raw)) => {
                    warnings.push(format!(
                        "{name}={raw:?} is not a canonical boolean (`0` or `1`)"
                    ));
                }
                _ => {}
            }
        }
    }

    if map.get("VICTORY_WC_BAR").is_some_and(|&v| v == "1")
        || map
            .get("VICTORY_WINDOWS_BAR_MB")
            .and_then(|v| v.to_str())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .is_some_and(|mb| mb > 0)
    {
        warnings.push(
            "VICTORY_WC_BAR / VICTORY_WINDOWS_BAR_MB enabled: CPU reads of write-combined PCIe BAR memory drop to ~100 MB/s on discrete GPUs".to_owned(),
        );
    }

    if map.get("VICTORY_PLACED_FILLS").is_some_and(|&v| v == "1") {
        warnings.push(
            "VICTORY_PLACED_FILLS=1 is active (non-default override; disable in victory-settings.txt if testing clean constants ordering)".to_owned(),
        );
    }

    if map.get("VICTORY_HW_RT").is_some_and(|&v| v == "1") {
        let tex_pct = map
            .get("VICTORY_TEXTURE_ROOM_PERCENT")
            .and_then(|v| v.to_str())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(82);
        let blas_pct = map
            .get("VICTORY_HWRT_BLAS_SHARE_PCT")
            .and_then(|v| v.to_str())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(10);
        let fg_on = map
            .get("VICTORY_FRAMEGEN_X")
            .and_then(|v| v.to_str())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .is_some_and(|x| x >= 2);
        let fg_pct = if fg_on { 12 } else { 0 };
        if tex_pct + blas_pct + fg_pct > 95 {
            warnings.push(format!(
                "VRAM budget sum ({tex_pct}% textures + {blas_pct}% HWRT BLAS + {fg_pct}% FG = {}%) exceeds 95% DXGI safe ceiling on 8-12 GB GPUs",
                tex_pct + blas_pct + fg_pct
            ));
        }
    }

    warnings
}

/// Scans `std::env::vars_os` at startup and logs any configuration warnings.
pub fn log_startup_audit() {
    let collected: Vec<(String, std::ffi::OsString)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v)))
        .filter(|(k, _)| k.starts_with("VICTORY_"))
        .collect();
    let refs = collected
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_os_str()));
    for warning in audit_env_pairs(refs) {
        tracing::warn!("config audit: {warning}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_bool_rejects_empty_and_parses_false_strings() {
        assert_eq!(parse_bool_strict(OsStr::new("1")), Ok(true));
        assert_eq!(parse_bool_strict(OsStr::new("true")), Ok(true));
        assert_eq!(parse_bool_strict(OsStr::new("0")), Ok(false));
        assert_eq!(parse_bool_strict(OsStr::new("false")), Ok(false));
        assert_eq!(parse_bool_strict(OsStr::new("off")), Ok(false));
        assert!(parse_bool_strict(OsStr::new("")).is_err());
        assert!(parse_bool_strict(OsStr::new("00")).is_err());
    }

    #[test]
    fn audit_catches_false_string_trap_and_vram_oversubscription() {
        let vars = [
            ("VICTORY_HW_RT", OsStr::new("1")),
            ("VICTORY_DLSS", OsStr::new("false")),
            ("VICTORY_TEXTURE_ROOM_PERCENT", OsStr::new("85")),
            ("VICTORY_HWRT_BLAS_SHARE_PCT", OsStr::new("14")),
            ("VICTORY_WC_BAR", OsStr::new("1")),
        ];
        let warnings = audit_env_pairs(vars);
        assert!(warnings.iter().any(|w| w.contains("VICTORY_DLSS")));
        assert!(warnings.iter().any(|w| w.contains("99%")));
        assert!(warnings.iter().any(|w| w.contains("VICTORY_WC_BAR")));
    }

    #[test]
    fn three_tier_switches_behave_as_documented() {
        let boot = BootSwitch::new(true);
        assert!(boot.get());
        let live = LiveSwitch::new(false);
        assert!(!live.get());
        live.set(true);
        assert!(live.get());
        let exp = ExperimentBits::new();
        exp.set_mask(0b1010);
        assert!(!exp.bit(0));
        assert!(exp.bit(1));
        assert!(exp.bit(3));
    }
}
