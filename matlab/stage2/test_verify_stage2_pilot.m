function tests = test_verify_stage2_pilot
% Functional adversarial fixtures for the Stage-2 pilot gate.
tests = functiontests(localfunctions);
end

function testValidFixturePassesAndEveryTrustBoundaryRejectsTampering(testCase)
root = string(tempname);
mkdir(root);
guard = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
modelHash = "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31";

% Untampered fixture is accepted; requested context remains authenticated.
[folder, csvPath] = makeFixture(root, "valid", modelHash);
report = verify_stage2_pilot(folder, csvPath);
verifyTrue(testCase, report.pass);
verifyEqual(testCase, report.success_count, 24);
verifyEqual(testCase, report.verified_file_count, 24);
verifyEqual(testCase, report.problem_count, 0);
verifyTrue(testCase, isfile(fullfile(folder, 'pilot_report.json')));
metadata = jsondecode(fileread(fullfile(folder, 'pilot_design_metadata.json')));
verifyEqual(testCase, string(metadata.formal_model_sha256), modelHash);
badPath = fullfile(folder, 'scenario_0001.mat');
d = load(badPath);
d.plant_context(1) = d.plant_context(1) + 0.01;
save(badPath, '-struct', 'd', '-v7');
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass);

[folder, csvPath] = makeFixture(root, "wrong_model_hash", modelHash);
badPath = fullfile(folder, 'scenario_0001.mat');
d = load(badPath);
d.meta.model_sha256_before = repmat('b', 1, 64);
d.meta.model_sha256_after = repmat('b', 1, 64);
save(badPath, '-struct', 'd', '-v7');
report = verify_stage2_pilot(folder, csvPath);
verifyFalse(testCase, report.pass, ...
    'Default verification must fail closed on a non-registered model hash.');

% A: saved labels are not trusted; raw trajectories and CSV event define them.
[folder, csvPath] = makeFixture(root, "forged_label", modelHash);
badPath = fullfile(folder, 'scenario_0001.mat');
d = load(badPath);
d.engineering_labels.voltage_window_ok = false; % raw voltage is compliant
save(badPath, '-struct', 'd', '-v7');
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass, ...
    'A forged saved compliance label must be detected.');

[folder, csvPath] = makeFixture(root, "forged_raw", modelHash);
badPath = fullfile(folder, 'scenario_0001.mat');
d = load(badPath);
d.v_pu(1) = 2.0; % pre-event raw state is nonphysical, labels remain true
save(badPath, '-struct', 'd', '-v7');
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass, ...
    'Pre-event physical validity must be recomputed from raw trajectories.');

% B: shard files take precedence over a stale merged index and must be complete.
[folder, csvPath] = makeFixture(root, "missing_shard", modelHash);
index = readtable(fullfile(folder, 'index.csv'), 'TextType', 'string');
writetable(index(1:12, :), fullfile(folder, 'index_shard_01_of_02.csv'));
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass, ...
    'A missing shard must invalidate the gate even if a stale index.csv exists.');

[folder, csvPath] = makeFixture(root, "rebuild_shards", modelHash);
index = readtable(fullfile(folder, 'index.csv'), 'TextType', 'string');
writetable(index(1:12, :), fullfile(folder, 'index_shard_01_of_02.csv'));
writetable(index(13:24, :), fullfile(folder, 'index_shard_02_of_02.csv'));
stale = index;
stale.status(1) = "fail";
stale.n_points(1) = 0;
writetable(stale, fullfile(folder, 'index.csv'));
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
rebuilt = readtable(fullfile(folder, 'index.csv'), 'TextType', 'string');
verifyTrue(testCase, report.pass);
verifyTrue(testCase, all(rebuilt.status == "ok"), ...
    'Complete shards must atomically replace stale index.csv on every run.');

% C: exact grid and column-vector shape are part of the data contract.
[folder, csvPath] = makeFixture(root, "grid_shape", modelHash);
badPath = fullfile(folder, 'scenario_0001.mat');
d = load(badPath);
d.t(2) = d.t(2) + 1e-6; % still finite, monotonic and same endpoints
d.v_src_pu = d.v_src_pu.'; % same number of finite values, wrong orientation
save(badPath, '-struct', 'd', '-v7');
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass, ...
    'Near-grid time and row-vector signals must both be rejected.');

% D: index status, point count and file presence must be mutually consistent.
[folder, csvPath] = makeFixture(root, "bad_status", modelHash);
index = readtable(fullfile(folder, 'index.csv'), 'TextType', 'string');
index.status(1) = "done";
writetable(index, fullfile(folder, 'index.csv'));
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass, ...
    'Only ok/fail status values are valid.');

[folder, csvPath] = makeFixture(root, "contradictory_fail", modelHash);
index = readtable(fullfile(folder, 'index.csv'), 'TextType', 'string');
index.status(1) = "fail";
% n_points remains 4001 and the MAT file remains present: both are forbidden.
writetable(index, fullfile(folder, 'index.csv'));
report = verify_stage2_pilot(folder, csvPath, ...
    ExpectedModelSha256=modelHash);
verifyFalse(testCase, report.pass, ...
    'A failed row must have zero points and no MAT trajectory.');

% F: a retry replaces fail by ok for the same ID, atomically and uniquely.
upsertPath = fullfile(root, 'upsert_index.csv');
row = table(7, "pilot", "fail", 0, "first failure", ...
    'VariableNames', {'id','split','status','n_points','message'});
upsert_stage2_index(upsertPath, row);
row.status = "ok";
row.n_points = 4001;
row.message = "";
upsert_stage2_index(upsertPath, row);
upserted = readtable(upsertPath, 'TextType', 'string');
verifyEqual(testCase, height(upserted), 1);
verifyEqual(testCase, upserted.id, 7);
verifyEqual(testCase, upserted.status, "ok");
verifyEqual(testCase, upserted.n_points, 4001);
end

function [folder, csvPath] = makeFixture(root, name, modelHash)
folder = fullfile(root, name);
mkdir(folder);
[csvPath, metadataPath, design] = prepare_stage2_pilot(folder);
metadata = jsondecode(fileread(metadataPath));
status = repmat("ok", height(design), 1);
n_points = repmat(4001, height(design), 1);
message = repmat("", height(design), 1);
index = table(design.id, design.split, design.config_id, design.event_id, ...
    status, n_points, message, 'VariableNames', ...
    {'id','split','config_id','event_id','status','n_points','message'});
writetable(index, fullfile(folder, 'index.csv'));

for i = 1:height(design)
    sc = design(i, :);
    t = (0:4000)' * 5e-5;
    v_pu = ones(size(t));
    v_dc = 1200 * ones(size(t));
    soc = sc.soc0 * ones(size(t));
    v_src_pu = ones(size(t));
    sag_flag = zeros(size(t));
    int_flag = zeros(size(t));
    theta_event = sc{1, {'r_sag','t_sag','T_sag','r_int','t_int','T_int'}};
    plant_context = sc{1, {'p_scale','q_scale','zgrid_scale','soc0','cdc_scale'}};
    input_combined = [theta_event, plant_context];
    actual_parameter_values = stage2_parameter_map(sc);
    engineering_labels = struct('pre_event_physical', true, ...
        'voltage_window_ok', true, 'dc_window_ok', true, ...
        'soc_window_ok', true);
    meta = struct('id', sc.id, 'split', char(sc.split), ...
        'config_id', sc.config_id, 'event_id', sc.event_id, ...
        'warmup_s', 2.0, 'record_duration_s', 0.2, ...
        'sample_step_s', 5e-5, 'model_sha256_before', char(modelHash), ...
        'model_sha256_after', char(modelHash), ...
        'scenario_csv_sha256', metadata.scenario_csv_sha256, ...
        'actual_parameter_values', actual_parameter_values);
    save(fullfile(folder, sprintf('scenario_%04d.mat', sc.id)), ...
        't','v_pu','v_dc','soc','v_src_pu','sag_flag','int_flag', ...
        'theta_event','plant_context','input_combined', ...
        'actual_parameter_values','engineering_labels','meta','-v7');
end
end
