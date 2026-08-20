function test_submission_controller_redesign(modelName)
%TEST_SUBMISSION_CONTROLLER_REDESIGN Warm-start 23-check regression.
%
% The production change this test catches is any controller implementation
% that still fails one or more unchanged submission acceptance checks after
% the mandatory 2 s electrical warm-up.

arguments
    modelName (1,1) string = "mv_storage_upqc_submission"
end

results = run_submission_acceptance( ...
    WarmupS=2.0, ModelName=modelName, ...
    WriteArtifacts=false);

assert(height(results) == 23, ...
    'acceptance table must contain exactly 23 checks');
failed = string(results.Test(~results.Passed));
assert(all(results.Passed), 'warm-start acceptance still fails: %s', ...
    strjoin(failed, '; '));

fprintf('warm-start controller regression passed: 23/23\n');
end
