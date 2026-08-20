function tests = test_prepare_stage2_pilot
% Contract tests for deterministic pilot artefacts and provenance.
tests = functiontests(localfunctions);
end

function testWritesDeterministicCsvAndHashMetadata(testCase)
outDir = string(tempname);
mkdir(outDir);
guard = onCleanup(@() rmdir(outDir, 's')); %#ok<NASGU>

[csvPath, metadataPath, design] = prepare_stage2_pilot(outDir);
verifyTrue(testCase, isfile(csvPath));
verifyTrue(testCase, isfile(metadataPath));
verifyEqual(testCase, height(design), 24);
verifyEqual(testCase, readtable(csvPath, 'TextType', 'string'), design);

metadata = jsondecode(fileread(metadataPath));
verifyEqual(testCase, metadata.schema, 'stage2-pilot-v1');
verifyEqual(testCase, metadata.row_count, 24);
verifyEqual(testCase, metadata.input_dimension, 11);
verifyEqual(testCase, string(metadata.event_columns(:))', ...
    ["r_sag","t_sag","T_sag","r_int","t_int","T_int"]);
verifyEqual(testCase, string(metadata.context_columns(:))', ...
    ["p_scale","q_scale","zgrid_scale","soc0","cdc_scale"]);
verifyEqual(testCase, strlength(string(metadata.scenario_csv_sha256)), 64);

% Re-writing the same fixed design must reproduce the exact CSV bytes/hash.
[~, metadataPath2] = prepare_stage2_pilot(outDir);
metadata2 = jsondecode(fileread(metadataPath2));
verifyEqual(testCase, metadata2.scenario_csv_sha256, ...
    metadata.scenario_csv_sha256);
end

