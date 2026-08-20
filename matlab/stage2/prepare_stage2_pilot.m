function [csvPath, metadataPath, design] = prepare_stage2_pilot(outDir)
%PREPARE_STAGE2_PILOT Write the fixed 24-row pilot and provenance metadata.
arguments
    outDir (1,1) string = fullfile(fileparts(mfilename('fullpath')), ...
        '..', 'data', 'pilot')
end

outDir = absolutePath(outDir);
if ~isfolder(outDir), mkdir(outDir); end
design = design_stage2_pilot();
csvPath = fullfile(outDir, 'pilot_scenarios.csv');
metadataPath = fullfile(outDir, 'pilot_design_metadata.json');
writetable(design, csvPath);
csvHash = sha256File(csvPath);

metadata = struct( ...
    'schema', 'stage2-pilot-v1', ...
    'row_count', height(design), ...
    'input_dimension', 11, ...
    'event_columns', {{'r_sag','t_sag','T_sag','r_int','t_int','T_int'}}, ...
    'context_columns', {{'p_scale','q_scale','zgrid_scale','soc0','cdc_scale'}}, ...
    'scenario_csv_sha256', csvHash, ...
    'formal_model_sha256', ...
        '331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31', ...
    'warmup_s', 2.0, ...
    'record_duration_s', 0.2, ...
    'sample_step_s', 5e-5, ...
    'design_function', 'design_stage2_pilot');
writeJson(metadataPath, metadata);
fprintf('wrote fixed Stage-2 pilot: %s (sha256 %s)\n', csvPath, csvHash);
end

function path = absolutePath(path)
path = string(java.io.File(char(path)).getCanonicalPath());
end

function writeJson(path, value)
fid = fopen(path, 'w');
assert(fid > 0, 'stage2:Pilot:CannotWrite', 'Cannot write %s', path);
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(value, PrettyPrint=true));
end

function digest = sha256File(path)
md = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(path, 'rb');
assert(fid > 0, 'stage2:Pilot:CannotHash', 'Cannot hash %s', path);
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
while ~feof(fid)
    bytes = fread(fid, 1024 * 1024, '*uint8');
    if ~isempty(bytes), md.update(typecast(bytes, 'int8')); end
end
bytes = typecast(md.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2).', 1, []));
end
