function make_submission_test(lockManifest, options)
%MAKE_SUBMISSION_TEST Simulate final targets only after experiment locking.
arguments
    lockManifest (1,1) string
    options.WarmupS (1,1) double {mustBePositive} = 2.0
    options.ModelName (1,1) string = "mv_storage_upqc_submission"
    options.ShardIndex (1,1) double {mustBeInteger,mustBePositive} = 1
    options.ShardCount (1,1) double {mustBeInteger,mustBePositive} = 1
end
assert(isfile(lockManifest), 'model-lock manifest not found: %s', lockManifest);
lock = jsondecode(fileread(lockManifest));
assert(isfield(lock, 'status') && string(lock.status) == "locked", ...
    'final-test simulation requires status="locked"');
assert(isfield(lock, 'final_test_csv_sha256'), ...
    'lock manifest lacks final_test_csv_sha256');

root = fileparts(mfilename('fullpath'));
outDir = fullfile(root, 'data_submission', 'final_test');
if ~isfolder(outDir), mkdir(outDir); end
csvPath = fullfile(outDir, 'scenarios.csv');
design = generate_submission_test(9031);
if isfile(csvPath)
    existing = readtable(csvPath, 'VariableNamingRule', 'preserve');
    assertDesignEquivalent(design, existing);
else
    writetable(design, csvPath);
end
actualHash = sha256TextFile(csvPath);
assert(strcmpi(actualHash, string(lock.final_test_csv_sha256)), ...
    'final-test CSV hash does not match the pre-simulation lock');
run_scenario_sweep(string(csvPath), string(outDir), ...
    WarmupS=options.WarmupS, RecordDurationS=0.2, ...
    ModelName=options.ModelName, ShardIndex=options.ShardIndex, ...
    ShardCount=options.ShardCount);
end

function digest = sha256TextFile(path)
md = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(path, 'rb');
assert(fid > 0, 'cannot hash file: %s', path);
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
while ~feof(fid)
    bytes = fread(fid, 1024 * 1024, '*uint8');
    if ~isempty(bytes), md.update(typecast(bytes, 'int8')); end
end
bytes = typecast(md.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2).', 1, []));
end

function assertDesignEquivalent(expected, actual)
assert(isequal(expected.Properties.VariableNames, ...
               actual.Properties.VariableNames) && ...
       height(expected) == height(actual), ...
    'frozen final-test design schema has changed');
for k = 1:width(expected)
    lhs = expected{:, k}; rhs = actual{:, k};
    if isnumeric(lhs)
        tol = 1e-12 * max(1, max(abs(lhs), [], 'all'));
        assert(all(abs(lhs - rhs) <= tol, 'all'), ...
            'frozen final-test design has changed');
    else
        assert(isequal(string(lhs), string(rhs)), ...
            'frozen final-test design has changed');
    end
end
end
