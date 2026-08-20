function tests = test_stage2_development_runner
tests = functiontests(localfunctions);
end

function testRunnerIsHashLockedAndShardIsolated(testCase)
runner = fullfile(fileparts(mfilename('fullpath')), ...
    'run_stage2_development.ps1');
launcher = fullfile(fileparts(mfilename('fullpath')), ...
    'launch_stage2_development.ps1');
verifyTrue(testCase, isfile(runner), 'Development runner is missing.');
verifyTrue(testCase, isfile(launcher), 'Development launcher is missing.');
text = fileread(runner);
launcherText = fileread(launcher);
tokens = {'development_scenarios.csv','data\development', ...
    'F18D6BFA3A7E3890CABE368877C0843900F97771FFF6EDBCD18ADB02D614946F', ...
    'pilot_shard','run_stage2_sweep','ShardIndex','ShardCount'};
% Development cache must not reuse the pilot cache; the negative token is
% checked separately to keep this a readable static safety contract.
verifyFalse(testCase, contains(text, tokens{4}));
for i = [1:3,5:7]
    verifyTrue(testCase, contains(text, tokens{i}), ...
        sprintf('Runner is missing safety token: %s', tokens{i}));
end
% MATLAB runs in the foreground of a hidden PowerShell wrapper.  Calling
% Start-Process for MATLAB itself fails in the managed environment because
% inherited Path/PATH entries collide case-insensitively.
verifyFalse(testCase, contains(text, 'Start-Process -FilePath $MatlabExe'));
verifyTrue(testCase, contains(text, '$env:MATLAB_PREFDIR = $PrefDir'));
verifyTrue(testCase, contains(text, '& $MatlabExe -wait -batch $Batch'));
verifyFalse(testCase, contains(text, '& $MatlabExe -prefdir'));
% Long MATLAB sessions leak handles in this Simscape model.  Production must
% recycle a worker after a bounded number of newly completed scenarios while
% retaining the atomic shard index for exact resume.
verifyTrue(testCase, contains(text, 'MaxNewScenarios=25'));
verifyTrue(testCase, contains(text, '$Completed -ge 950'));
% Concurrent MATLAB workers must not share user preferences/toolbox caches.
% Shared R2022b preferences corrupt toolbox_cache and can deadlock process
% shutdown after a bounded 25-scenario session, preventing the next session.
verifyTrue(testCase, contains(text, 'development_pref_shard_'));
verifyTrue(testCase, contains(text, 'MATLAB_PREFDIR'));
verifyTrue(testCase, contains(launcherText, 'Start-Process'));
verifyTrue(testCase, contains(launcherText, '-WindowStyle Hidden'));
end
