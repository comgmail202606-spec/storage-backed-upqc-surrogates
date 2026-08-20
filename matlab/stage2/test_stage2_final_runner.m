function tests=test_stage2_final_runner
% Static runner contract tests never launch the production blind simulation.
tests=functiontests(localfunctions);
end

function testWorkerUsesFixedPathsPreAuditAndBoundedRecycle(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'run_stage2_final.ps1'));
required=["data\final_test\final_scenarios.csv","data\final_test\final_design_metadata.json", ...
    "data\development\development_scenarios.csv","results\method_lock.json", ...
    "data\final_test_generation_claim.json","data\final_test_seed_commit.json", ...
    "data\final_test_publish_receipt.json","validate_stage2_final_design", ...
    "verify_method_lock","MaxNewScenarios=25"];
for token=required,verifyTrue(testCase,contains(source,token),"missing "+token);end
verifyTrue(testCase,contains(source,'[IO.File]::AppendAllText'));
verifyFalse(testCase,contains(source,'Remove-Item'));
verifyFalse(testCase,contains(source,'-Force -Path $FinalDir'));
verifyFalse(testCase,contains(source,'Where-Object { $_ -match '',fail,'' }'));
end

function testCoordinatorWaitsForAllShardsThenPublishesFinalReport(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
required=["run_stage2_final.ps1","Wait-Process","MaxFailureRate=0", ...
    "Profile='final'","final_report.json","simulation_attempts.jsonl", ...
    "index_shard_{0:D2}_of_{1:D2}.csv","Assert-FinalInventory", ...
    "verify_published_blind_final(pre_simulation=True)", ...
    "verify_published_blind_final(pre_simulation=False)","Copy-Item", ...
    "archived_shard_indexes","AttemptArchiveDir","complete==set(range(1,", ...
    "LastWriteTimeUtc","CoordinatorStart"];
for token=required,verifyTrue(testCase,contains(source,token),"missing "+token);end
copyAt=firstPosition(source,'Copy-Item -LiteralPath $ShardIndexPath');
verifyAt=firstPosition(source,'& matlab -wait -batch $Verify');
cleanupAt=firstPosition(source,'Remove-Item -LiteralPath $ShardIndexPath');
postAt=firstPosition(source,'verify_published_blind_final(pre_simulation=False)');
verifyTrue(testCase,copyAt<verifyAt&&verifyAt<cleanupAt&&cleanupAt<postAt, ...
    'archive, verify, shard cleanup and post-audit order is unsafe');
verifyTrue(testCase,contains(source,'Stage2FinalSimulationCoordinatorV1'));
verifyTrue(testCase,contains(source,'WaitOne(0)'));
verifyTrue(testCase,contains(source,"'not all workers launched'"));
end

function testAttemptLogAppendHelperRetainsFailureBeforeSuccess(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
log=fullfile(root,'attempts.jsonl');
attemptId="20260812T0000001234567Z";
append_stage2_final_attempt(log,"failed",attemptId,1,1,4,"simulator exited 1");
append_stage2_final_attempt(log,"succeeded",attemptId,2,1,4,"");
lines=splitlines(strip(fileread(log)));
verifyEqual(testCase,numel(lines),2);
first=jsondecode(lines{1});last=jsondecode(lines{2});
verifyEqual(testCase,first.status,'failed');verifyEqual(testCase,last.status,'succeeded');
verifyEqual(testCase,first.session,1);verifyEqual(testCase,last.session,2);
verifyEqual(testCase,first.attempt_id,char(attemptId));
verifyEqual(testCase,sort(fieldnames(first)),sort({'schema';'attempt_id';'session'; ...
    'status';'shard_index';'shard_count';'message';'recorded_utc'}));
end

function testFourShardLogsAreIndependentAndEveryLineIsJson(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
attemptId="20260812T0000001234567Z";futures=parallel.FevalFuture.empty(0,4);
for shard=1:4
    log=fullfile(root,sprintf('shard_%02d.jsonl',shard));
    futures(shard)=parfeval(backgroundPool,@append_stage2_final_attempt,0, ...
        log,"succeeded",attemptId,1,shard,4,"shard complete");
end
wait(futures);
for shard=1:4
    log=fullfile(root,sprintf('shard_%02d.jsonl',shard));
    lines=splitlines(strip(fileread(log)));verifyEqual(testCase,numel(lines),1);
    row=jsondecode(lines{1});verifyEqual(testCase,row.shard_index,shard);
    verifyEqual(testCase,row.shard_count,4);verifyEqual(testCase,row.status,'succeeded');
end
end

function testCoordinatorAcceptsOnlyStrictRecoverablePartialInventory(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
required=["Assert-FinalInventory","scenario_(?<id>","index_shard_(?<shard>", ...
    "Import-Csv","SuccessfulIds","MatIds","Recovery inventory", ...
    "index.csv","final_report.json","ShardCount"];
for token=required,verifyTrue(testCase,contains(source,token),"missing "+token);end
verifyTrue(testCase,contains(source,'verify_method_lock'));
verifyTrue(testCase,contains(source,'validate_stage2_final_design'));
end

function testPerShardDurableLogsAndDeterministicMerge(testCase)
worker=fileread(fullfile(fileparts(mfilename('fullpath')),'run_stage2_final.ps1'));
coordinator=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
verifyTrue(testCase,contains(worker,'AttemptLogPath'));
verifyTrue(testCase,contains(worker,'[IO.File]::AppendAllText'));
verifyFalse(testCase,contains(worker,'Add-Content'));
verifyTrue(testCase,contains(coordinator,'attempt_shards'));
verifyTrue(testCase,contains(coordinator,'Sort-Object'));
verifyTrue(testCase,contains(coordinator,'ConvertFrom-Json'));
verifyTrue(testCase,contains(coordinator,'[IO.File]::AppendAllText'));
verifyFalse(testCase,contains(coordinator,'Add-Content'));
end

function testCoordinatorRetainsPriorAttemptArchive(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
verifyTrue(testCase,contains(source,"$AttemptId"));
verifyTrue(testCase,contains(source,"New-Item -ItemType Directory -Path $AttemptArchiveDir"));
verifyFalse(testCase,contains(source,"New-Item -ItemType Directory -Force -Path $AttemptArchiveDir"));
verifyFalse(testCase,contains(source,"Remove-Item -LiteralPath $AttemptArchiveDir"));
end

function testCoordinatorUsesRecoverableTwoPhaseCommitForEveryCrashWindow(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
required=["final_commit_state.json","stage2-final-simulation-commit-v1", ...
    "phase='shards_complete'","phase='verified'","phase='post_audited'", ...
    "Resume-FinalCommit","Restore-ShardIndexes","Publish-CommitState", ...
    "commit finalized","verify_published_blind_final(pre_simulation=False)"];
for token=required,verifyTrue(testCase,contains(source,token),"missing "+token);end
verifyTrue(testCase,firstPosition(source,"phase='verified'") < ...
    firstPosition(source,'verify_published_blind_final(pre_simulation=False)'));
verifyTrue(testCase,firstPosition(source,"phase='post_audited'") < ...
    firstPosition(source,"'commit finalized'"));
verifyTrue(testCase,contains(source,"index.csv"));
verifyTrue(testCase,contains(source,"final_report.json"));
end

function testPostAuditResumeIgnoresAlreadyWrittenCoordinatorSuccess(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
verifyTrue(testCase,contains(source, ...
    "1 <= int(r.get('shard_index',-1)) <= $ShardCount"), ...
    'post-audit completion set must exclude coordinator shard zero on resume');
verifyTrue(testCase,contains(source,'Test-CoordinatorSuccessEvent'));
end

function testCoordinatorFinalizesOnlyFromPostAuditedPhase(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
verifyTrue(testCase,contains(source,"if ($Commit.phase -ne 'post_audited')"));
verifyTrue(testCase,contains(source,'Refusing to finalize a commit before post audit'));
end

function testCoordinatorRejectsIndexAndReportHashSwapAfterMarkerRead(testCase)
source=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
verifyTrue(testCase,contains(source,'Assert-CommittedCanonicalFiles'));
verifyTrue(testCase,contains(source,'Canonical final index/report changed after marker validation'));
verifyTrue(testCase,contains(source,'Assert-CommittedCanonicalFiles $Commit $FinalDir'));
end

function testPartialRecoveryAndVerifierShareExactIndexDesignContract(testCase)
runner=fileread(fullfile(fileparts(mfilename('fullpath')),'launch_stage2_final.ps1'));
verifier=fileread(fullfile(fileparts(mfilename('fullpath')),'verify_stage2_dataset.m'));
columns=["id","split","config_id","event_id","p_scale","q_scale", ...
    "zgrid_scale","soc0","cdc_scale","r_sag","t_sag","T_sag", ...
    "r_int","t_int","T_int","status","sim_seconds","n_points","message"];
for name=columns
    verifyTrue(testCase,contains(runner,"'"+name+"'"),"runner missing "+name);
    verifyTrue(testCase,contains(verifier,"'"+name+"'"),"verifier missing "+name);
end
verifyTrue(testCase,contains(runner,'Assert-IndexRowsMatchDesign'));
verifyTrue(testCase,contains(verifier,'validateFinalIndex'));
verifyTrue(testCase,contains(runner,'1.0e-12'));
verifyTrue(testCase,contains(verifier,'1e-12'));
end

function position=firstPosition(source,token)
positions=strfind(source,token);assert(~isempty(positions),'test:MissingToken', ...
    'missing expected runner token: %s',token);
position=positions(1);
end
