function report = verify_stage2_pilot(dataDir, scenarioCsv, options)
%VERIFY_STAGE2_PILOT Verify Gate A without filtering engineering failures.
arguments
    dataDir (1,1) string
    scenarioCsv (1,1) string
    options.ExpectedModelSha256 (1,1) string = ...
        "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"
end
dataDir = absolutePath(dataDir);
scenarioCsv = absolutePath(scenarioCsv);
assert(isfolder(dataDir), 'stage2:Verify:MissingData', ...
    'Pilot data directory does not exist: %s', dataDir);
assert(isfile(scenarioCsv), 'stage2:Verify:MissingCsv', ...
    'Pilot scenario CSV does not exist: %s', scenarioCsv);

design = readtable(scenarioCsv, 'TextType', 'string');
indexPath = fullfile(dataDir, 'index.csv');
shardProblems = rebuildShardIndexes(dataDir, indexPath);
assert(isfile(indexPath), 'stage2:Verify:MissingIndex', ...
    'No index.csv or shard indexes exist.');
index = readtable(indexPath, 'TextType', 'string');

problems = strings(0, 1);
problems = [problems; shardProblems];
if height(design) ~= 24
    problems(end+1) = "Pilot design does not contain 24 rows.";
end
if ~all(ismember({'id','status','n_points'}, index.Properties.VariableNames))
    problems(end+1) = "Index is missing id/status/n_points.";
end
if height(index) ~= height(design) || ...
        numel(unique(index.id)) ~= height(index) || ...
        ~isequal(sort(index.id), sort(design.id))
    problems(end+1) = "Index IDs do not exactly match the design.";
end

csvHash = sha256File(scenarioCsv);
if any(~ismember(index.status, ["ok","fail"]))
    problems(end+1) = "Index status must be exactly ok or fail.";
end
successMask = index.status == "ok";
failureMask = index.status == "fail";
failureCount = sum(failureMask);
if failureCount > 1
    problems(end+1) = sprintf("Infrastructure/solver failures exceed one: %d.", ...
        failureCount);
end
if any(index.n_points(successMask) ~= 4001)
    problems(end+1) = "One or more successful index rows do not report 4001 points.";
end
if any(index.n_points(failureMask) ~= 0)
    problems(end+1) = "Every failed index row must report zero points.";
end

for i = 1:height(index)
    matPath = fullfile(dataDir, sprintf('scenario_%04d.mat', index.id(i)));
    if index.status(i) == "ok" && ~isfile(matPath)
        problems(end+1) = sprintf("OK ID %d has no MAT file.", index.id(i));
    elseif index.status(i) == "fail" && isfile(matPath)
        problems(end+1) = sprintf("Failed ID %d unexpectedly has a MAT file.", ...
            index.id(i));
    end
end

verified = 0;
engineeringNoncompliance = 0;
for i = 1:height(index)
    if index.status(i) ~= "ok", continue; end
    id = index.id(i);
    row = design(design.id == id, :);
    if height(row) ~= 1
        problems(end+1) = sprintf("ID %d is missing or duplicated in design.", id);
        continue
    end
    matPath = fullfile(dataDir, sprintf('scenario_%04d.mat', id));
    if ~isfile(matPath)
        problems(end+1) = sprintf("ID %d has no MAT file.", id);
        continue
    end
    try
        d = load(matPath);
        required = {'t','v_pu','v_dc','soc','v_src_pu','sag_flag', ...
            'int_flag','theta_event','plant_context','input_combined', ...
            'actual_parameter_values','engineering_labels','meta'};
        assert(all(isfield(d, required)), 'missing required MAT variables');
        signalNames = {'t','v_pu','v_dc','soc','v_src_pu', ...
            'sag_flag','int_flag'};
        for j = 1:numel(signalNames)
            signalName = signalNames{j};
            assert(iscolumn(d.(signalName)) && numel(d.(signalName)) == 4001, ...
                '%s must be a 4001-sample column vector', signalName);
        end
        expectedTime = (0:4000)' * 5e-5;
        assert(isequal(d.t, expectedTime), ...
            'time grid must exactly equal (0:4000)''*5e-5');
        assert(all(isfinite([d.t(:);d.v_pu(:);d.v_dc(:);d.soc(:); ...
            d.v_src_pu(:);d.sag_flag(:);d.int_flag(:)])), ...
            'one or more trajectories are non-finite');
        expectedEvent = row{1, {'r_sag','t_sag','T_sag', ...
            'r_int','t_int','T_int'}};
        expectedContext = row{1, {'p_scale','q_scale','zgrid_scale', ...
            'soc0','cdc_scale'}};
        assert(isequalTol(d.theta_event, expectedEvent, 1e-12), ...
            'stored event differs from CSV');
        assert(isequalTol(d.plant_context, expectedContext, 1e-12), ...
            'stored context differs from CSV');
        assert(isequalTol(d.input_combined, ...
            [expectedEvent, expectedContext], 1e-12) && ...
            numel(d.input_combined) == 11, 'combined input contract failed');
        expectedMap = stage2_parameter_map(row);
        assert(structEqualTol(d.actual_parameter_values, expectedMap, 1e-12), ...
            'stored mapped parameters differ from requested values');
        assert(structEqualTol(d.meta.actual_parameter_values, ...
            expectedMap, 1e-12), ...
            'metadata mapped parameters differ from requested values');
        assert(d.meta.id == id && d.meta.config_id == row.config_id && ...
            d.meta.event_id == row.event_id, 'metadata IDs differ from CSV');
        assert(abs(d.meta.warmup_s - 2.0) < eps && ...
            abs(d.meta.record_duration_s - 0.2) < eps && ...
            abs(d.meta.sample_step_s - 5e-5) < 1e-15, ...
            'metadata time contract failed');
        assert(strcmp(d.meta.scenario_csv_sha256, csvHash), ...
            'scenario CSV hash differs');
        assert(strcmp(d.meta.model_sha256_before, ...
            d.meta.model_sha256_after), 'model hash changed during simulation');
        if isfield(d.meta, 'model')
            assert(strcmp(d.meta.model, 'mv_storage_upqc_submission'), ...
                'metadata names a different source model');
        end
        if strlength(options.ExpectedModelSha256) > 0
            assert(strcmp(d.meta.model_sha256_before, ...
                options.ExpectedModelSha256), 'unexpected formal-model hash');
        end
        recomputedLabels = recomputeEngineeringLabels(d, row);
        assert(labelsExactlyEqual(d.engineering_labels, recomputedLabels), ...
            'saved engineering labels differ from raw-trajectory recomputation');
        assert(recomputedLabels.pre_event_physical, ...
            'pre-event state is not physically valid');
        isCompliant = recomputedLabels.voltage_window_ok && ...
            recomputedLabels.dc_window_ok && recomputedLabels.soc_window_ok;
        engineeringNoncompliance = engineeringNoncompliance + ~isCompliant;
        verified = verified + 1;
    catch ME
        problems(end+1) = sprintf("ID %d: %s", id, ME.message);
    end
end

report = struct( ...
    'schema', 'stage2-pilot-report-v1', ...
    'pass', isempty(problems), ...
    'design_count', height(design), ...
    'index_count', height(index), ...
    'success_count', sum(successMask), ...
    'failure_count', failureCount, ...
    'verified_file_count', verified, ...
    'engineering_noncompliance_count', engineeringNoncompliance, ...
    'problem_count', numel(problems), ...
    'problems', {cellstr(problems)}, ...
    'scenario_csv_sha256', csvHash, ...
    'expected_model_sha256', char(options.ExpectedModelSha256), ...
    'verified_utc', char(datetime('now', 'TimeZone', 'UTC', ...
        'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX')));
writeJson(fullfile(dataDir, 'pilot_report.json'), report);
fprintf('Stage-2 pilot gate: pass=%d, success=%d, failures=%d, problems=%d.\n', ...
    report.pass, report.success_count, report.failure_count, report.problem_count);
end

function problems = rebuildShardIndexes(dataDir, indexPath)
files = dir(fullfile(dataDir, 'index_shard_*_of_*.csv'));
problems = strings(0, 1);
if isempty(files), return; end
shardIndex = zeros(numel(files), 1);
shardCount = zeros(numel(files), 1);
for i = 1:numel(files)
    token = regexp(files(i).name, ...
        '^index_shard_(\d+)_of_(\d+)\.csv$', 'tokens', 'once');
    if isempty(token)
        problems(end+1) = "Malformed shard-index filename: " + files(i).name;
        continue
    end
    shardIndex(i) = str2double(token{1});
    shardCount(i) = str2double(token{2});
end
counts = unique(shardCount(shardCount > 0));
if numel(counts) ~= 1
    problems(end+1) = "Shard index files do not declare one common ShardCount.";
    return
end
expectedCount = counts(1);
if ~isequal(sort(shardIndex)', 1:expectedCount)
    problems(end+1) = "Shard indexes are incomplete; require exactly 1..ShardCount.";
    return
end
parts = cell(numel(files), 1);
for i = 1:numel(files)
    parts{i} = readtable(fullfile(files(i).folder, files(i).name), ...
        'TextType', 'string');
end
index = sortrows(vertcat(parts{:}), 'id');
assert(numel(unique(index.id)) == height(index), ...
    'stage2:Verify:DuplicateShardId', 'Duplicate IDs across shard indexes.');
atomicWriteTable(index, indexPath);
end

function atomicWriteTable(value, target)
temp = string(target) + ".tmp." + string(char(java.util.UUID.randomUUID)) + ".csv";
guard = onCleanup(@() deleteIfExists(temp)); %#ok<NASGU>
writetable(value, temp, 'FileType', 'text');
[ok, message] = movefile(temp, target, 'f');
assert(ok, 'stage2:Verify:AtomicIndex', ...
    'Could not atomically replace index.csv: %s', message);
end

function deleteIfExists(path)
if isfile(path), delete(path); end
end

function labels = recomputeEngineeringLabels(d, row)
preEnd = min(row.t_sag, row.t_int);
pre = d.t < preEnd;
labels = struct( ...
    'pre_event_physical', any(pre) && ...
        all(isfinite([d.v_pu(pre);d.v_dc(pre);d.soc(pre)])) && ...
        all(d.v_pu(pre) > 0.5 & d.v_pu(pre) < 1.5) && ...
        all(d.v_dc(pre) > 100 & d.v_dc(pre) < 2500) && ...
        all(d.soc(pre) >= 0 & d.soc(pre) <= 100), ...
    'voltage_window_ok', all(d.v_pu >= 0.85 & d.v_pu <= 1.15), ...
    'dc_window_ok', all(d.v_dc > 100 & d.v_dc < 2500), ...
    'soc_window_ok', all(d.soc >= 0 & d.soc <= 100));
end

function tf = labelsExactlyEqual(saved, expected)
fields = fieldnames(expected);
tf = isstruct(saved) && isequal(sort(fieldnames(saved)), sort(fields));
for i = 1:numel(fields)
    field = fields{i};
    tf = tf && islogical(saved.(field)) && isscalar(saved.(field)) && ...
        isequal(saved.(field), expected.(field));
end
end

function tf = isequalTol(a, b, tol)
tf = isnumeric(a) && isnumeric(b) && isequal(size(a), size(b)) && ...
    all(abs(double(a(:)) - double(b(:))) <= tol);
end

function tf = structEqualTol(a, b, tol)
fields = fieldnames(b);
tf = isstruct(a) && isequal(fieldnames(a), fields);
for i = 1:numel(fields)
    f = fields{i};
    tf = tf && isnumeric(a.(f)) && isnumeric(b.(f)) && ...
        abs(double(a.(f)) - double(b.(f))) <= tol;
end
end

function writeJson(path, value)
fid = fopen(path, 'w');
assert(fid > 0, 'stage2:Verify:CannotWrite', 'Cannot write %s', path);
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(value, PrettyPrint=true));
end

function path = absolutePath(path)
path = string(java.io.File(char(path)).getCanonicalPath());
end

function digest = sha256File(path)
md = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(path, 'rb');
assert(fid > 0, 'stage2:Verify:Hash', 'Cannot hash %s', path);
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
while ~feof(fid)
    bytes = fread(fid, 1024 * 1024, '*uint8');
    if ~isempty(bytes), md.update(typecast(bytes, 'int8')); end
end
bytes = typecast(md.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2).', 1, []));
end
