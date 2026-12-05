use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};

use crate::{MdState, barostat::PRESSURE_SCALING_ENABLED};

const KJ_PER_KCAL: f64 = 4.184;

pub(crate) struct RunLog {
    writer: BufWriter<File>,
    started: Instant,
    start_step: usize,
    start_time: f64,
    end_step: Option<usize>,
    interval: usize,
    last_step: Option<usize>,
    last_pressure: Option<f32>,
    file_write_time: Duration,
    acceleration_clamps: usize,
    error: Option<io::Error>,
}

impl RunLog {
    pub(crate) fn new(
        dir: &Path,
        md: &MdState,
        end_step: Option<usize>,
        dt: f32,
    ) -> io::Result<Self> {
        let mut writer = BufWriter::new(File::create(dir.join("md.log"))?);
        writeln!(
            writer,
            "Dynamics molecular dynamics {}",
            env!("CARGO_PKG_VERSION")
        )?;
        writeln!(writer, "Output directory: {}", dir.display())?;
        writeln!(writer, "\nInput parameters:")?;
        writeln!(writer, "  Force field     {:?}", md.cfg.ff_family)?;
        writeln!(writer, "  Integrator      {}", md.cfg.integrator)?;
        writeln!(writer, "  Time step       {dt} ps")?;
        if let Some(end_step) = end_step {
            writeln!(writer, "  Requested steps {end_step}")?;
        }
        writeln!(writer, "  Target temp.    {} K", md.cfg.temp_target)?;
        writeln!(writer, "  Constraints     {:?}", md.cfg.hydrogen_constraint)?;
        writeln!(writer, "  Solvent         {}", md.cfg.solvent)?;
        let interval = md.cfg.snapshot_handlers.gromacs.nstlog.unwrap_or(0) as usize;
        writeln!(writer, "  Log interval    {interval} steps")?;
        if let Some(cfg) = &md.cfg.barostat_cfg {
            if PRESSURE_SCALING_ENABLED {
                writeln!(writer, "  Target pressure {} bar", cfg.pressure_target)?;
            } else {
                writeln!(writer, "  Pressure scaling disabled in Dynamics")?;
            }
        }

        let atoms = md.atoms.len() + 3 * md.water.len();
        let [x, y, z] = (md.cell.extent / 10.).to_arr();
        writeln!(
            writer,
            "\nSystem: {atoms} atoms, {} rigid waters",
            md.water.len()
        )?;
        writeln!(writer, "Box: {x:.5} x {y:.5} x {z:.5} nm")?;
        if md.system_potential.is_some() {
            writeln!(writer, "Forces: external system potential")?;
        } else {
            writeln!(writer, "Short-range forces: {}", md.short_range_device())?;
            writeln!(writer, "Reciprocal PME: {}", md.pme_device())?;
        }
        writeln!(
            writer,
            "\nStarted Dynamics output at step {} ({:.5} ps)",
            md.step_count, md.time,
        )?;
        writer.flush()?;

        Ok(Self {
            writer,
            started: Instant::now(),
            start_step: md.step_count,
            start_time: md.time,
            end_step,
            interval,
            last_step: None,
            last_pressure: None,
            file_write_time: Duration::ZERO,
            acceleration_clamps: 0,
            error: None,
        })
    }

    fn write_step(&mut self, step: usize, time: f64, energies: [f64; 4]) -> io::Result<()> {
        let [potential, kinetic, temperature, pressure] = energies;
        let total = potential + kinetic;
        writeln!(self.writer, "\n{:>15}{:>15}", "Step", "Time (ps)")?;
        writeln!(self.writer, "{step:>15}{time:>15.5}")?;
        writeln!(self.writer, "\n   Energies (kJ/mol)")?;
        writeln!(
            self.writer,
            "{:>15}{:>15}{:>15}{:>17}{:>16}",
            "Potential", "Kinetic En.", "Total Energy", "Temperature (K)", "Pressure (bar)",
        )?;
        writeln!(
            self.writer,
            "{potential:>15.5e}{kinetic:>15.5e}{total:>15.5e}{temperature:>17.5e}{pressure:>16.5e}",
        )?;
        self.writer.flush()?;
        self.last_step = Some(step);

        Ok(())
    }

    fn finish(mut self, md: &MdState, output_error: Option<&io::Error>) -> io::Result<()> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }

        let elapsed = self.started.elapsed().as_secs_f64();
        let steps = md.step_count.saturating_sub(self.start_step);
        let time = md.time - self.start_time;
        if self.interval != 0
            && self.last_step != Some(md.step_count)
            && let Some(pressure) = self.last_pressure
        {
            self.write_step(md.step_count, md.time, md.log_energies(pressure))?;
        }

        writeln!(self.writer, "\n   T I M E   A C C O U N T I N G\n")?;
        if self.start_step == 0
            && let Ok(timing) = md.computation_time()
        {
            writeln!(self.writer, "{timing}")?;
        }
        writeln!(
            self.writer,
            "Output write time (s): {:.3}",
            self.file_write_time.as_secs_f64()
        )?;
        writeln!(self.writer, "Wall time (s): {elapsed:.3}")?;
        if elapsed > 0. && steps > 0 {
            let ns_per_day = (time / 1_000.) / elapsed * 86_400.;
            let ms_per_step = elapsed * 1_000. / steps as f64;
            writeln!(self.writer, "                 (ns/day)      (ms/step)")?;
            writeln!(
                self.writer,
                "Performance: {ns_per_day:>12.3}{ms_per_step:>15.3}"
            )?;
        }
        if let Some(error) = output_error {
            writeln!(self.writer, "Output error: {error}")?;
        }
        if self.acceleration_clamps > 0 {
            writeln!(
                self.writer,
                "Warning: Clamped solute accelerations {} times.",
                self.acceleration_clamps,
            )?;
        }
        if let Some(error) = &md.force_error {
            writeln!(
                self.writer,
                "Stopped Dynamics at step {}: {error}",
                md.step_count
            )?;
        } else if self.end_step.is_some_and(|step| md.step_count < step) {
            writeln!(
                self.writer,
                "Stopped Dynamics early at step {}",
                md.step_count
            )?;
        } else {
            writeln!(self.writer, "Finished Dynamics at step {}", md.step_count)?;
        }

        self.writer.flush()
    }
}

impl MdState {
    pub(crate) fn log_output_write_time(&mut self, elapsed: Duration) {
        if let Some(log) = &mut self.run_log {
            log.file_write_time += elapsed;
        }
    }

    pub(crate) fn log_acceleration_clamps(&mut self, count: usize) {
        if let Some(log) = &mut self.run_log {
            log.acceleration_clamps += count;
        }
    }

    pub(crate) fn update_run_log(&mut self, pressure: f32) {
        let Some(log) = &mut self.run_log else {
            return;
        };
        log.last_pressure = Some(pressure);
        if log.error.is_some() || log.interval == 0 || !self.step_count.is_multiple_of(log.interval)
        {
            return;
        }

        let energies = self.log_energies(pressure);
        let log = self.run_log.as_mut().unwrap();
        log.error = log.write_step(self.step_count, self.time, energies).err();
    }

    pub(crate) fn finish_run_log(&mut self, output_error: Option<&io::Error>) -> io::Result<()> {
        self.run_log
            .take()
            .map_or(Ok(()), |log| log.finish(self, output_error))
    }

    fn log_energies(&self, pressure: f32) -> [f64; 4] {
        [
            self.potential_energy * KJ_PER_KCAL,
            self.kinetic_energy * KJ_PER_KCAL,
            self.measure_temperature(),
            f64::from(pressure),
        ]
    }

    fn short_range_device(&self) -> &'static str {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if let Some(kernels) = &self.gpu_kernels {
            return match &kernels.primary {
                #[cfg(feature = "cuda")]
                crate::gpu_backend::Kernel::Cuda(_) => "CUDA",
                #[cfg(feature = "hip")]
                crate::gpu_backend::Kernel::Hip(_) => "HIP",
            };
        }

        "CPU"
    }

    fn pme_device(&self) -> &'static str {
        if self.cfg.overrides.long_range_recip_disabled || self.pme_recip.is_none() {
            return "disabled";
        }

        #[cfg(any(feature = "cufft", feature = "vkfft"))]
        if self.pme_recip.as_ref().is_some_and(|pme| pme.gpu_ready()) {
            return "CUDA";
        }

        "CPU"
    }
}
