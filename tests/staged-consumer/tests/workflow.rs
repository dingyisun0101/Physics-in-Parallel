//! Real engine/socket/storage integration through public consumer APIs.

use scientific_workflow::{
    RunHandle,
    client::Outcome,
    persistence::{JsonPayloadDecoderRegistry, StoredStateSeriesReader},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{Duration, Instant},
};

struct Project {
    root: tempfile::TempDir,
    input: PathBuf,
}

/// Exercise the real engine, backend admission and verified recording through the math API.
#[cfg(feature = "math-workflow")]
#[test]
fn mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror() {
    for precision in ["f32", "f64"] {
        let project = Project::new(
            json!({}),
            5,
            std::thread::available_parallelism().unwrap().get(),
            1,
        );
        let config = project.input.join("wf_configs");
        let mut study: Value =
            serde_json::from_slice(&fs::read(config.join("study.json")).unwrap()).unwrap();
        study["phases"]["simulate"]["tasks"][0]["simulation"] = "staged-math-series".into();
        study["phases"]["simulate"]["tasks"][0]["record"] =
            json!({"values":{"at":["initial","final"]}});
        fs::write(
            config.join("study.json"),
            serde_json::to_vec(&study).unwrap(),
        )
        .unwrap();
        let parameters = json!({"staged-math-series":{"entries":3,"initial_value":"1","increment":"0.5","precision":precision}});
        fs::write(
            config.join("parameters.json"),
            serde_json::to_vec(&parameters).unwrap(),
        )
        .unwrap();
        let handle = project.start();
        let status = wait(&handle);
        assert_eq!(status.outcome, Outcome::Completed, "{status:?}");
        let artifacts = recordings(&handle);
        assert_eq!(artifacts.len(), 1);
        let metadata: Value =
            serde_json::from_reader(artifacts[0].reader("metadata.json").unwrap()).unwrap();
        assert_eq!(
            metadata["user_metadata"]["workflow"]["compute"]["resource"],
            "backend_managed"
        );
        let decoders = JsonPayloadDecoderRegistry::new()
            .with_json_field::<Vec<f64>>("values")
            .unwrap();
        let records = StoredStateSeriesReader::from_artifacts(artifacts[0].clone(), decoders)
            .unwrap()
            .read_stream_as_state_series("values")
            .unwrap();
        let values: Vec<_> = records
            .iter()
            .map(|state| {
                (
                    state.time().iteration(),
                    state.payload::<Vec<f64>>("values").unwrap().clone(),
                )
            })
            .collect();
        assert_eq!(values, vec![(0, vec![1.; 3]), (5, vec![3.5; 3])]);
        assert_eq!(
            fs::read(config.join("parameters.json")).unwrap(),
            serde_json::to_vec(&parameters).unwrap()
        );
    }
}
impl Project {
    fn new(
        scientific_parameters: Value,
        target_iteration: u64,
        cpu_budget: usize,
        task_count: usize,
    ) -> Self {
        let root = tempfile::tempdir().unwrap();
        let input = root.path().join("input");
        fs::create_dir_all(input.join("wf_configs")).unwrap();
        let study = json!({"workflow_schema":2,"phases":{"simulate":{"max_concurrency":2,"tasks":(0..task_count).map(|_|json!({"simulation":"staged-series", "run_until":{"iteration":target_iteration}, "record":{"values":{"every_iterations":2}}, "timeout_ms":15000})).collect::<Vec<_>>()}}});
        let runtime = json!({"threads":cpu_budget,"compute":{"mode":"auto"},"interface":"headless", "persistence":{"chunk_target_mb":1,"queue_capacity_mb":2}, "storage":{"backend":"filesystem","root":root.path().join("results")},"workspace":{"root":root.path().join("work"),"max_bytes":2_000_000_000_u64}});
        for (name, value) in [
            ("study", study),
            ("runtime", runtime),
            ("parameters", json!({"staged-series":scientific_parameters})),
        ] {
            fs::write(
                input.join(format!("wf_configs/{name}.json")),
                serde_json::to_vec(&value).unwrap(),
            )
            .unwrap();
        }
        Self { root, input }
    }
    fn isolated(&self, threads: usize) {
        let config = self.input.join("wf_configs");
        let mut runtime: Value =
            serde_json::from_slice(&fs::read(config.join("runtime.json")).unwrap()).unwrap();
        runtime["compute"]["mode"] = "isolated".into();
        let mut study: Value =
            serde_json::from_slice(&fs::read(config.join("study.json")).unwrap()).unwrap();
        for task in study["phases"]["simulate"]["tasks"].as_array_mut().unwrap() {
            task["resources"] = json!({"threads":threads});
        }
        fs::write(
            config.join("runtime.json"),
            serde_json::to_vec(&runtime).unwrap(),
        )
        .unwrap();
        fs::write(
            config.join("study.json"),
            serde_json::to_vec(&study).unwrap(),
        )
        .unwrap();
    }

    fn record(&self, recordings: Value) {
        let study_path = self.input.join("wf_configs/study.json");
        let mut study: Value = serde_json::from_slice(&fs::read(&study_path).unwrap()).unwrap();
        for task in study["phases"]["simulate"]["tasks"].as_array_mut().unwrap() {
            task["record"] = recordings.clone();
        }
        fs::write(study_path, serde_json::to_vec(&study).unwrap()).unwrap();
    }

    fn start(&self) -> RunHandle {
        let output = Command::new(env!("CARGO_BIN_EXE_staged-workflow"))
            .args(["--workflow-start"])
            .arg(&self.input)
            .output()
            .unwrap();
        if !output.status.success() {
            for workspace in fs::read_dir(self.root.path().join("work"))
                .into_iter()
                .flatten()
                .flatten()
            {
                let log = workspace.path().join("engine.log");
                if let Ok(contents) = fs::read_to_string(log) {
                    eprintln!("{contents}");
                }
            }
        }
        assert!(
            output.status.success(),
            "Workflow startup exited with {}; stdout: {}; stderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
}

fn wait(handle: &RunHandle) -> scientific_workflow::client::Status {
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        let status = match handle.client().and_then(|c| c.status()) {
            Ok(status) => status,
            Err(_) => serde_json::from_slice(
                &fs::read(handle.workspace.join("records/status.json")).unwrap(),
            )
            .unwrap(),
        };
        if status.outcome.terminal() {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = handle.client().and_then(|c| c.cancel());
            panic!("CPU integration exceeded its bounded completion deadline");
        }
        std::thread::sleep(Duration::from_millis(15));
    }
}

fn recordings(handle: &RunHandle) -> Vec<scientific_workflow::artifact::ArtifactSet> {
    let archive = scientific_workflow::open_run(&handle.storage, &handle.run_id).unwrap();
    archive
        .manifest()
        .artifacts
        .keys()
        .filter_map(|key| key.strip_suffix("/metadata.json"))
        .map(|prefix| {
            scientific_workflow::artifact::ArtifactSet::new(archive.clone(), prefix).unwrap()
        })
        .collect()
}

#[test]
fn workflow_executes_and_verifies_two_independent_cpu_tasks_in_each_precision() {
    for precision in ["f32", "f64"] {
        let project = Project::new(
            json!({"initial_conditions":[0.0,-2.0,7.0],"precision":precision}),
            5,
            std::thread::available_parallelism().unwrap().get(),
            2,
        );
        if precision == "f64" {
            project.isolated(std::thread::available_parallelism().unwrap().get());
        }
        let authored = fs::read(project.input.join("wf_configs/parameters.json")).unwrap();
        let handle = project.start();
        let status = wait(&handle);
        assert_eq!(status.outcome, Outcome::Completed, "{status:?}");
        let paths = recordings(&handle);
        assert_eq!(paths.len(), 2);
        for path in paths {
            let metadata: Value =
                serde_json::from_reader(path.reader("metadata.json").unwrap()).unwrap();
            assert_eq!(
                metadata["user_metadata"]["workflow"]["compute"]["resource"],
                "backend_managed"
            );
            let decoders = JsonPayloadDecoderRegistry::new()
                .with_json_field::<Vec<f64>>("values")
                .unwrap();
            let series = StoredStateSeriesReader::from_artifacts(path, decoders)
                .unwrap()
                .read_stream_as_state_series("values")
                .unwrap();
            assert_eq!(
                series
                    .iter()
                    .map(|s| s.time().iteration())
                    .collect::<Vec<_>>(),
                vec![0, 2, 4, 5]
            );
            for state in series.iter() {
                let step = state.time().iteration() as f64;
                assert_eq!(
                    *state.payload::<Vec<f64>>("values").unwrap(),
                    vec![step, -2.0 + step, 7.0 + step]
                );
            }
        }
        assert_eq!(
            fs::read(project.input.join("wf_configs/parameters.json")).unwrap(),
            authored
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn workflow_admits_real_gpu_runs_and_records_actual_backend_facts() {
    let project = Project::new(
        json!({"initial_conditions":[1.0,2.0,3.0]}),
        5,
        std::thread::available_parallelism().unwrap().get(),
        2,
    );
    let config = project.input.join("wf_configs");
    let mut study: Value =
        serde_json::from_slice(&fs::read(config.join("study.json")).unwrap()).unwrap();
    for task in study["phases"]["simulate"]["tasks"].as_array_mut().unwrap() {
        task["simulation"] = "staged-gpu-qualification".into();
    }
    fs::write(
        config.join("study.json"),
        serde_json::to_vec(&study).unwrap(),
    )
    .unwrap();
    fs::write(
        config.join("parameters.json"),
        serde_json::to_vec(
            &json!({"staged-gpu-qualification":{"initial_conditions":[1.0,2.0,3.0]}}),
        )
        .unwrap(),
    )
    .unwrap();
    let mut runtime: Value =
        serde_json::from_slice(&fs::read(config.join("runtime.json")).unwrap()).unwrap();
    runtime["compute"]["execution"] =
        json!({"mode":"mixed", "require_gpu":true, "gpu_memory_limit_bytes":1_048_576});
    fs::write(
        config.join("runtime.json"),
        serde_json::to_vec(&runtime).unwrap(),
    )
    .unwrap();
    let handle = project.start();
    let status = wait(&handle);
    assert_eq!(status.outcome, Outcome::Completed, "{status:?}");
    let artifacts = recordings(&handle);
    assert_eq!(artifacts.len(), 2);
    for artifact in artifacts {
        let metadata: Value =
            serde_json::from_reader(artifact.reader("metadata.json").unwrap()).unwrap();
        let compute = &metadata["user_metadata"]["workflow"]["compute"];
        assert_eq!(compute["gpu_scope"], "process_visible");
        assert_eq!(compute["execution"]["mode"], "mixed");
        assert_eq!(
            compute["environment"]["implementation"],
            format!("staged-compute {}", staged_compute::VERSION)
        );
        assert!(
            compute["environment"]["devices"]
                .as_array()
                .unwrap()
                .iter()
                .any(|device| device
                    .as_str()
                    .is_some_and(|identity| identity.starts_with("cuda:")))
        );
        let decoders = JsonPayloadDecoderRegistry::new()
            .with_json_field::<Vec<f64>>("values")
            .unwrap();
        let series = StoredStateSeriesReader::from_artifacts(artifact, decoders)
            .unwrap()
            .read_stream_as_state_series("values")
            .unwrap();
        assert_eq!(
            series
                .iter()
                .last()
                .unwrap()
                .payload::<Vec<f64>>("values")
                .unwrap(),
            &[6.0, 7.0, 8.0]
        );
    }
}

#[test]
fn workflow_rejects_partial_cpu_admission_without_initializing_or_creating_outputs() {
    let capacity = std::thread::available_parallelism().unwrap().get();
    let project = Project::new(json!({"initial_conditions":[1.0]}), 1, capacity + 1, 1);
    let output = Command::new(env!("CARGO_BIN_EXE_staged-workflow"))
        .arg("--workflow-check")
        .arg(&project.input)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("requires all"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!project.root.path().join("results").exists());
    assert!(!project.root.path().join("work").exists());
    if capacity > 1 {
        let isolated = Project::new(json!({"initial_conditions":[1.0]}), 1, capacity, 1);
        isolated.isolated(capacity - 1);
        let output = Command::new(env!("CARGO_BIN_EXE_staged-workflow"))
            .arg("--workflow-check")
            .arg(&isolated.input)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("requires all"));
        assert!(!isolated.root.path().join("results").exists());
    }
}

#[test]
fn workflow_failure_keeps_last_successful_observation_and_no_success_receipt() {
    let project = Project::new(
        json!({"initial_conditions":[1.0],"fail_at":3}),
        5,
        std::thread::available_parallelism().unwrap().get(),
        1,
    );
    let handle = project.start();
    assert_eq!(wait(&handle).outcome, Outcome::Failed);
    let paths = recordings(&handle);
    assert_eq!(paths.len(), 1);
    let metadata: Value =
        serde_json::from_reader(paths[0].reader("metadata.json").unwrap()).unwrap();
    assert_eq!(metadata["status"]["state"], "failed");
    assert_eq!(
        metadata["streams"][0]["chunks"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["last_iteration"],
        2,
        "{metadata}"
    );
    let archive = scientific_workflow::open_run(&handle.storage, &handle.run_id).unwrap();
    assert!(
        !archive
            .manifest()
            .artifacts
            .keys()
            .any(|key| key.ends_with("workflow-result.json"))
    );
}

#[test]
fn workflow_cancels_between_bounded_retained_transitions() {
    let project = Project::new(
        json!({"initial_conditions":[1.0]}),
        10_000_000,
        std::thread::available_parallelism().unwrap().get(),
        1,
    );
    let handle = project.start();
    let client = handle.client().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut advanced = false;
    while Instant::now() < deadline {
        let status = client.status().unwrap();
        if status
            .tasks
            .values()
            .any(|task| task["iteration"].as_u64().is_some_and(|step| step > 0))
        {
            advanced = true;
            break;
        }
        if status.outcome.terminal() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    client.cancel().unwrap();
    assert_eq!(wait(&handle).outcome, Outcome::Cancelled);
    assert!(
        advanced,
        "cancellation must follow a real retained transition"
    );
}

#[test]
fn simulation_records_backend_reductions_and_snapshots_on_separate_schedules() {
    let project = Project::new(
        json!({"initial_conditions":[1.0,2.0,3.0]}),
        5,
        std::thread::available_parallelism().unwrap().get(),
        1,
    );
    project.record(json!({"total":{"every_iterations":2},"values":{"at":["initial","final"]}}));
    let handle = project.start();
    assert_eq!(wait(&handle).outcome, Outcome::Completed);
    let artifacts = recordings(&handle);
    assert_eq!(artifacts.len(), 1);
    let decoders = JsonPayloadDecoderRegistry::new()
        .with_json_field::<Vec<f64>>("values")
        .unwrap()
        .with_json_field::<f64>("total")
        .unwrap();
    let reader = StoredStateSeriesReader::from_artifacts(artifacts[0].clone(), decoders).unwrap();
    let totals = reader.read_stream_as_state_series("total").unwrap();
    assert_eq!(
        totals
            .iter()
            .map(|state| (
                state.time().iteration(),
                *state.payload::<f64>("total").unwrap()
            ))
            .collect::<Vec<_>>(),
        vec![(0, 6.0), (2, 12.0), (4, 18.0), (5, 21.0)]
    );
    let snapshots = reader.read_stream_as_state_series("values").unwrap();
    assert_eq!(
        snapshots
            .iter()
            .map(|state| state.time().iteration())
            .collect::<Vec<_>>(),
        vec![0, 5]
    );
    assert_eq!(
        snapshots
            .iter()
            .last()
            .unwrap()
            .payload::<Vec<f64>>("values")
            .unwrap(),
        &vec![6.0, 7.0, 8.0]
    );
}

#[test]
fn invalid_recording_intent_fails_check_without_creating_execution_outputs() {
    for recording in [
        json!({"unknown":{"every_iterations":1}}),
        json!({"values":{"every_iterations":0}}),
        json!({"values":{"at":["initial"]}}),
        json!({"values":{"every_iterations":2,"at":["initial","final"]}}),
    ] {
        let project = Project::new(
            json!({"initial_conditions":[1.0]}),
            3,
            std::thread::available_parallelism().unwrap().get(),
            1,
        );
        project.record(recording);
        let output = Command::new(env!("CARGO_BIN_EXE_staged-workflow"))
            .arg("--workflow-check")
            .arg(&project.input)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!project.root.path().join("results").exists());
        assert!(!project.root.path().join("work").exists());
    }
}
