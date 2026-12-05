//! Misc utility functions.

use std::{
    fmt::{Display, Formatter},
    io,
    io::ErrorKind,
};

use bio_files::{AtomGeneric, BondGeneric};

use crate::{COMPUTATION_TIME_RATIO, ParamError};

pub(crate) fn save_bincode<T: bincode::Encode>(path: &std::path::Path, data: &T) -> io::Result<()> {
    let encoded =
        bincode::encode_to_vec(data, bincode::config::standard()).map_err(io::Error::other)?;
    std::fs::write(path, encoded)
}

pub(crate) fn load_from_bytes_bincode<T: bincode::Decode<()>>(buffer: &[u8]) -> io::Result<T> {
    bincode::decode_from_slice(buffer, bincode::config::standard())
        .map(|(value, _)| value)
        .map_err(io::Error::other)
}

/// Build a list of indices that relate atoms that are connected by covalent bonds.
/// For each outer atom index, the inner values are indices of the atom it's bonded to.
///
/// Note: If you store bonds with atom indices directly, you may wish to build this in a faster
/// way and cache it, vice this serial-number lookup.
pub(crate) fn build_adjacency_list(
    atoms: &[AtomGeneric],
    bonds: &[BondGeneric],
) -> Result<Vec<Vec<usize>>, ParamError> {
    use std::collections::{HashMap, HashSet};
    let indices: HashMap<_, _> = atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.serial_number, i))
        .collect();
    if indices.len() != atoms.len() {
        return Err(ParamError::new("Duplicate atom serial number"));
    }
    let mut result = vec![Vec::new(); atoms.len()];
    let mut seen = HashSet::new();
    for bond in bonds {
        let Some((&i, &j)) = indices
            .get(&bond.atom_0_sn)
            .zip(indices.get(&bond.atom_1_sn))
        else {
            return Err(ParamError::new(
                "Bond refers to an absent atom serial number",
            ));
        };
        if i == j || !seen.insert((i.min(j), i.max(j))) {
            return Err(ParamError::new("Self bond or duplicate bond"));
        }
        result[i].push(j);
        result[j].push(i);
    }
    for neighbors in &mut result {
        neighbors.sort_unstable();
    }
    Ok(result)
}

/// The output of `ComputationTime`, averaged over step count. In μs.
#[derive(Debug)]
pub struct ComputationTime {
    pub step_count: usize,
    pub bonded: u32,
    pub non_bonded_short_range: u32,
    pub ewald_long_range: u32,
    pub neighbor_all: u32,
    pub neighbor_rebuild: u32,
    pub neighbor_rebuild_ratio: f32,
    pub integration: u32,
    pub ambient: u32,
    pub snapshots: u32,
    /// Others substracted from `total`. Assumes no overlap. Uses `neighbor_all`, since `neighbor_rebuild`
    /// is part of it.
    pub other: i32,
    pub total: u32,
}

impl Display for ComputationTime {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        writeln!(
            f,
            "Time per step over {} steps (bonded, short-range, integration and coupling sampled every {COMPUTATION_TIME_RATIO} steps):",
            self.step_count
        )?;

        writeln!(f, "--Bonded: {} μs", self.bonded)?;
        writeln!(
            f,
            "--Non-bonded (short-range): {} μs",
            self.non_bonded_short_range
        )?;
        writeln!(f, "--Non-bonded (long-range): {} μs", self.ewald_long_range)?;

        writeln!(f, "--Neighbor rebuild: {} μs", self.neighbor_rebuild)?;
        writeln!(
            f,
            "--Neighbor rebuild ratio: {:.2}",
            self.neighbor_rebuild_ratio
        )?;

        writeln!(f, "--Integration: {} μs", self.integration)?;
        writeln!(f, "--Baro/Thermo: {} μs", self.ambient)?;
        writeln!(f, "--Snapshots: {} μs", self.snapshots)?;
        writeln!(f, "--Other and sampling difference: {} μs", self.other)?;
        writeln!(f, "--Total: {} μs", self.total)?;

        Ok(())
    }
}

/// We use this to monitor performance, by component. We track
/// Times are in μs. todo: Add integration time, H Shaking, Water settle, SPME rebuild etc A/R.
#[derive(Debug, Default)]
pub struct ComputationTimeSums {
    pub bonded_sum: u64,
    pub non_bonded_short_range_sum: u64,
    pub ewald_long_range_sum: u64,
    /// The ratio doesn't apply to neighbors; log each time we do this.
    /// `neighbor_all` includes code that determines when we need to rebuild.
    /// note: The neighbor rebuild makes up the large majority of the time taken of neighbor_all.
    /// todo: Consider removing one or the other.
    pub neighbor_all_sum: u64,
    /// Just the actual rebuild time; not each time.
    pub neighbor_rebuild_sum: u64,
    pub neighbor_rebuild_count: u16,
    pub integration_sum: u64,
    /// Thermostat, barostat, sim box rebuilds.
    /// todo: Split this up into these components if it's significantly large.
    pub ambient_sum: u64,
    pub snapshot_sum: u64,
    /// If the other values don't add up to nearly this, parts we haven't counted
    /// make up a significant amount of the computation time; we may need to include them.
    pub total: u64,
}

impl ComputationTimeSums {
    pub fn time_per_step(&self, num_steps: usize) -> io::Result<ComputationTime> {
        if num_steps == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "No steps to perform the computation on",
            ));
        }

        let sample_count = num_steps.div_ceil(COMPUTATION_TIME_RATIO) as u64;
        let sampled = |v: u64| (v / sample_count) as u32;
        let per_step = |v: u64| (v / num_steps as u64) as u32;

        let bonded = sampled(self.bonded_sum);
        let non_bonded_short_range = sampled(self.non_bonded_short_range_sum);
        let ewald_long_range = per_step(self.ewald_long_range_sum);
        let neighbor_all = per_step(self.neighbor_all_sum);
        let neighbor_rebuild = per_step(self.neighbor_rebuild_sum);
        let integration = sampled(self.integration_sum);
        let ambient = sampled(self.ambient_sum);
        let snapshots = per_step(self.snapshot_sum);
        let total = per_step(self.total);

        let other = total as i32
            - (bonded
                + non_bonded_short_range
                + ewald_long_range
                + neighbor_all
                + integration
                + ambient
                + snapshots) as i32;

        Ok(ComputationTime {
            step_count: num_steps,
            bonded,
            non_bonded_short_range,
            ewald_long_range,
            neighbor_all,
            neighbor_rebuild,
            neighbor_rebuild_ratio: self.neighbor_rebuild_count as f32 / num_steps as f32,
            integration,
            ambient,
            snapshots,
            other,
            total,
        })
    }
}
