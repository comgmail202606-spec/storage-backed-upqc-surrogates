function tests = test_stage2_pilot_design
% Contract tests for the deterministic Stage-2 engineering pilot design.
tests = functiontests(localfunctions);
end

function testPilotHasTwelveConfigsAndTwoLegalAnchors(testCase)
design = design_stage2_pilot();

verifyEqual(testCase, height(design), 24);
verifyEqual(testCase, design.Properties.VariableNames, ...
    {'id','split','config_id','event_id','p_scale','q_scale','zgrid_scale', ...
     'soc0','cdc_scale','r_sag','t_sag','T_sag','r_int','t_int','T_int'});
verifyEqual(testCase, design.id', 1:24);
verifyEqual(testCase, unique(design.config_id)', 1:12);
verifyEqual(testCase, unique(design.event_id)', 1:2);
verifyEqual(testCase, unique(design.split), "pilot");
verifyEqual(testCase, accumarray(design.config_id, 1), repmat(2, 12, 1));

for eventId = 1:2
    rows = design(design.event_id == eventId, :);
    verifyEqual(testCase, height(unique(rows(:, {'r_sag','t_sag','T_sag', ...
        'r_int','t_int','T_int'}), 'rows')), 1);
    row = rows(1, :);
    verifyGreaterThanOrEqual(testCase, row.r_sag, 0);
    verifyGreaterThanOrEqual(testCase, row.r_int, 0);
    verifyGreaterThan(testCase, row.T_sag, 0);
    verifyGreaterThan(testCase, row.T_int, 0);
    verifyLessThanOrEqual(testCase, row.t_sag + row.T_sag, 0.2);
    verifyLessThanOrEqual(testCase, row.t_int + row.T_int, 0.2);
    verifyTrue(testCase, row.t_sag + row.T_sag <= row.t_int || ...
        row.t_int + row.T_int <= row.t_sag);
end
end

function testPilotContextsCoverExactPreregisteredConfigurations(testCase)
design = design_stage2_pilot();
contexts = unique(design(:, {'config_id','p_scale','q_scale','zgrid_scale', ...
    'soc0','cdc_scale'}), 'rows', 'stable');

verifyEqual(testCase, height(contexts), 12);
verifyEqual(testCase, contexts{1, 2:6}, [1, 1, 1, 80, 1]);
verifyEqual(testCase, contexts{2, 2:6}, [0.75, 1, 1, 80, 1]);
verifyEqual(testCase, contexts{3, 2:6}, [1.25, 1, 1, 80, 1]);
verifyEqual(testCase, contexts{4, 2:6}, [1, 0.75, 1, 80, 1]);
verifyEqual(testCase, contexts{5, 2:6}, [1, 1.25, 1, 80, 1]);
verifyEqual(testCase, contexts{6, 2:6}, [1, 1, 0.65, 80, 1]);
verifyEqual(testCase, contexts{7, 2:6}, [1, 1, 1.60, 80, 1]);
verifyEqual(testCase, contexts{8, 2:6}, [1, 1, 1, 60, 1]);
verifyEqual(testCase, contexts{9, 2:6}, [1, 1, 1, 94, 1]);
verifyEqual(testCase, contexts{10, 2:6}, [1, 1, 1, 80, 0.90]);
verifyEqual(testCase, contexts{11, 2:6}, [1, 1, 1, 80, 1.10]);
verifyEqual(testCase, contexts{12, 2:6}, [1.25, 1.25, 1.60, 60, 0.90]);
end
