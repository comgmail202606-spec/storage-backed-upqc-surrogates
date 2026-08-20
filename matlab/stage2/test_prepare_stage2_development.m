function tests = test_prepare_stage2_development
tests = functiontests(localfunctions);
end

function testCsvAndMetadataAreAuthenticated(testCase)
out = string(tempname); mkdir(out);
guard = onCleanup(@() rmdir(out,'s')); %#ok<NASGU>
[csvPath, metaPath, design] = prepare_stage2_development(out);
roundTrip = readtable(csvPath,'TextType','string');
verifyEqual(testCase, roundTrip{:,1:4}, design{:,1:4});
verifyEqual(testCase, roundTrip.split, design.split);
verifyEqual(testCase, roundTrip{:,5:15}, design{:,5:15}, 'AbsTol', 1e-12);
m = jsondecode(fileread(metaPath));
verifyEqual(testCase, m.schema, 'stage2-development-design-v1');
verifyEqual(testCase, m.row_count, 950);
verifyEqual(testCase, m.formal_model_sha256, ...
    '331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31');
verifyEqual(testCase, strlength(string(m.scenario_csv_sha256)), 64);
verifyEqual(testCase,m.scenario_csv_sha256, ...
    'f18d6bfa3a7e3890cabe368877c0843900f97771fff6edbcd18adb02d614946f');
verifyEqual(testCase,m.preregistered_csv_sha256,m.scenario_csv_sha256);
verifyEqual(testCase, numel(fieldnames(m.fixed_seeds)), 12);
verifyTrue(testCase, isfield(m, 'context_ranges'));
verifyTrue(testCase, isfield(m, 'split_counts'));
verifyEqual(testCase,m.unique_config_count,575);
verifyEqual(testCase,m.unique_event_count,950);
verifyEqual(testCase,m.config_policy,'575 globally unique configurations');
verifyEqual(testCase,m.event_policy,'950 globally unique event IDs and vectors');
[~, metaPath2] = prepare_stage2_development(out);
m2 = jsondecode(fileread(metaPath2));
verifyEqual(testCase, m2.scenario_csv_sha256, m.scenario_csv_sha256);
end
