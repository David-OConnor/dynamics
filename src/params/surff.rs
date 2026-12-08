//! SURFF: ORCA 7's universal force field. ORCA builds and evaluates it, and runs its MD; this
//! crate's integrator can't. `prepare` builds it for one molecule, for its charges.
//! See `bio_files::orca::surff`.

use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};

use bio_files::{
    AtomGeneric,
    orca::{
        run::find_executable,
        surff::{self, Surff, SurffParams},
    },
};

use super::{
    ForceFieldBackend, ForceFieldFamily, ParameterizationOptions, TypedTopology,
    potential::{SystemPotential, SystemPotentialBackend},
};
use crate::{AtomDynamics, HydrogenConstraint, MdConfig, MolDynamics, ParamError, SimBox, Solvent};

#[derive(Clone, Debug, Default)]
pub struct SurffSet {
    /// ORCA 7 or newer. Otherwise `ORCA_EXECUTABLE`, then `orca` on PATH.
    pub executable: Option<PathBuf>,
    /// Integer system charge in e; defaults to zero. Input partial charges are ignored.
    pub total_charge: Option<f64>,
    /// ALPB implicit solvent, using a GFN-FF solvent name, e.g. `water`. `None` is vacuum.
    pub alpb_solvent: Option<String>,
    /// The `%SURFF` block.
    pub options: Surff,
    /// Setting this kills a running ORCA.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl SurffSet {
    pub fn charge(&self) -> Result<i32, ParamError> {
        let charge = self.total_charge.unwrap_or(0.);
        if !charge.is_finite() || (charge - charge.round()).abs() >= 1e-6 {
            return Err(ParamError::new(
                "SURFF total charge must be a finite integer",
            ));
        }

        Ok(charge.round() as i32)
    }

    pub fn validated_alpb_solvent(&self) -> Result<Option<&str>, ParamError> {
        let solvent = self.alpb_solvent.as_deref().map(str::trim);
        if solvent.is_some_and(|s| {
            s.is_empty()
                || s.chars()
                    .any(|c| c.is_whitespace() || c.is_control() || c == ')')
        }) {
            return Err(ParamError::new(
                "SURFF ALPB solvent must be a single solvent name, such as water or methanol",
            ));
        }

        Ok(solvent)
    }

    pub fn executable(&self) -> Result<PathBuf, ParamError> {
        self.executable
            .clone()
            .or_else(find_executable)
            .ok_or_else(|| {
                ParamError::new("SURFF needs ORCA 7: install it, and put `orca` on PATH")
            })
    }

    /// Build SURFF for this molecule, with its bonds as the topology, and read its terms and
    /// charges. Runs ORCA; blocking.
    pub fn build(&self, molecule: &MolDynamics) -> Result<SurffParams, ParamError> {
        let atoms: Vec<AtomGeneric> = match &molecule.atom_posits {
            Some(posits) => molecule
                .atoms
                .iter()
                .zip(posits)
                .map(|(a, p)| AtomGeneric {
                    posit: *p,
                    ..a.clone()
                })
                .collect(),
            None => molecule.atoms.clone(),
        };

        surff::parameterize(
            &self.executable()?,
            &atoms,
            &molecule.bonds,
            self.charge()?,
            self.validated_alpb_solvent()?,
            &self.options,
            self.cancel.as_deref(),
        )
        .map_err(|e| ParamError::new(&format!("SURFF: {e}")))
    }
}

impl ForceFieldBackend for SurffSet {
    fn name(&self) -> &str {
        ForceFieldFamily::OrcaSurff.name()
    }

    fn system_potential(&self) -> Option<&dyn SystemPotentialBackend> {
        Some(self)
    }

    fn assign_atom_types<'a>(
        &'a self,
        _: &'a MolDynamics,
        _: &ParameterizationOptions,
    ) -> Result<Box<dyn TypedTopology + 'a>, ParamError> {
        Err(ParamError::new(
            "SURFF uses a whole-system potential, not classical parameter tables",
        ))
    }
}

impl SystemPotentialBackend for SurffSet {
    fn validate_config(&self, cfg: &MdConfig) -> Result<(), ParamError> {
        if !matches!(cfg.solvent, Solvent::None)
            || cfg.barostat_cfg.is_some()
            || cfg.hydrogen_constraint != HydrogenConstraint::Flexible
        {
            return Err(ParamError::new(
                "SURFF requires no generated solvent or barostat, and flexible hydrogens. Use \
                 MdConfig::for_family; set SurffSet::alpb_solvent for implicit solvent.",
            ));
        }

        self.validated_alpb_solvent()?;
        self.charge()?;

        Ok(())
    }

    fn prepare(&self, molecule: &MolDynamics) -> Result<MolDynamics, ParamError> {
        let params = self.build(molecule)?;

        let mut result = molecule.clone();
        for (atom, source) in result.atoms.iter_mut().zip(&params.atoms) {
            atom.force_field_type = Some(format!("surff_{}", atom.element.to_letter()));
            atom.partial_charge = Some(source.charge as f32);
        }
        result.explicit_params = None;
        result.mol_specific_params = None;

        Ok(result)
    }

    fn create(
        &self,
        _: &[AtomDynamics],
        _: &SimBox,
        _: &[MolDynamics],
    ) -> Result<Box<dyn SystemPotential>, ParamError> {
        Err(ParamError::new(
            "SURFF runs in ORCA; this integrator can't evaluate it. Run its MD with ORCA.",
        ))
    }
}
