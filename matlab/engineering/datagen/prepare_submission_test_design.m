function design = prepare_submission_test_design(options)
%PREPARE_SUBMISSION_TEST_DESIGN Write/hash inputs without simulating targets.
arguments
    options.Seed (1,1) double = 9031
end
root = fileparts(mfilename('fullpath'));
outDir = fullfile(root, 'data_submission', 'final_test');
if ~isfolder(outDir), mkdir(outDir); end
csvPath = fullfile(outDir, 'scenarios.csv');
design = generate_submission_test(options.Seed);
if isfile(csvPath)
    existing = readtable(csvPath, 'VariableNamingRule', 'preserve');
    assertDesignEquivalent(design, existing);
else
    writetable(design, csvPath);
end
assert(isempty(dir(fullfile(outDir, 'scenario_*.mat'))), ...
    'final-test targets already exist before the model lock');
metadata = struct('seed', options.Seed, 'n_scenarios', height(design), ...
    'csv_sha256', sha256File(csvPath), 'targets_generated', false, ...
    'created_utc', char(datetime('now', 'TimeZone', 'UTC', ...
        'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX')));
fid = fopen(fullfile(outDir, 'design_metadata.json'), 'w');
assert(fid > 0, 'cannot write final-test design metadata');
fprintf(fid, '%s', jsonencode(metadata, PrettyPrint=true)); fclose(fid);
fprintf('final-test inputs frozen (targets absent): %s\n', csvPath);
end

function digest = sha256File(path)
md = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(path, 'rb'); assert(fid > 0, 'cannot hash file: %s', path);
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
