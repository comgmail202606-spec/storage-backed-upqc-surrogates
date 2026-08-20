function tests=test_validate_stage2_final_design
% Blind-final design authentication without running the formal simulator.
tests=functiontests(localfunctions);
end

function testAcceptsExactFiveByFiftyAndRejectsIdentityOrMetadataTamper(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,T]=fixture(root);
audit=validate_stage2_final_design(csvPath,metadataPath,developmentPath, ...
    lockPath,claimPath,seedPath,receiptPath);
verifyTrue(testCase,audit.pass);
verifyEqual(testCase,audit.row_count,250);
verifyEqual(testCase,audit.unique_config_count,250);
verifyEqual(testCase,audit.unique_event_count,250);
verifyEqual(testCase,audit.formal_system_voltage_v,10000);

T.config_id(2)=T.config_id(1);writetable(T,csvPath);
verifyError(testCase,@()validate_stage2_final_design( ...
    csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath), ...
    'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
m=jsondecode(fileread(metadataPath));m.method_lock_sha256=repmat('b',1,64);
writeJson(metadataPath,m);
verifyError(testCase,@()validate_stage2_final_design( ...
    csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath), ...
    'stage2:Final:Design');
end

function testRejectsDevelopmentCollisionAndInvalidRange(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,T]=fixture(root);
D=readtable(developmentPath,'TextType','string');
D.config_id(1)=T.config_id(1);writetable(D,developmentPath);
verifyError(testCase,@()validate_stage2_final_design( ...
    csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath), ...
    'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,T]=fixture(root);
T.p_scale(T.split=="final_grid")=.5;writetable(T,csvPath);refreshHashes( ...
    csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath);
verifyError(testCase,@()validate_stage2_final_design( ...
    csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath), ...
    'stage2:Final:Design');
end

function testRejectsMutableClaimAndBrokenThreeRecordHashChain(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
c=jsondecode(fileread(claimPath));c.status='published';writeJson(claimPath,c);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
s=jsondecode(fileread(seedPath));s.generation_claim_sha256=repmat('9',1,64); ...
    writeJson(seedPath,s);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
r=jsondecode(fileread(receiptPath));r.seed_commit_sha256=repmat('8',1,64); ...
    writeJson(receiptPath,r);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');
end

function testRejectsDeepAuditTamper(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
lock=jsondecode(fileread(lockPath));lock.unbound='tamper';writeJson(lockPath,lock);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
m=jsondecode(fileread(metadataPath));m.proposed_treatment='M_ERM';writeJson(metadataPath,m);
r=jsondecode(fileread(receiptPath));r.metadata_sha256=localSha(metadataPath);writeJson(receiptPath,r);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
s=jsondecode(fileread(seedPath));s.authorization_snapshot_sha256=repmat('7',1,64); ...
    writeJson(seedPath,s);r=jsondecode(fileread(receiptPath));r.seed_commit_sha256=localSha(seedPath); ...
    writeJson(receiptPath,r);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
r=jsondecode(fileread(receiptPath));r.unexpected='not allowed';writeJson(receiptPath,r);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');
end

function testRejectsAuditTargetOrTimestampTamper(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
c=jsondecode(fileread(claimPath));c.target=char(tempdir);writeJson(claimPath,c);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');

[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
c=jsondecode(fileread(claimPath));c.claimed_utc='not-utc';writeJson(claimPath,c);
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');
end

function testAcceptsPythonIsoformatFractionsAndEnforcesAuditOrder(testCase)
root=string(tempname);mkdir(root);guard=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
[csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,~]=fixture(root);
stamps=pythonIsoformatFixture(root);
rewriteAuditTimes(claimPath,seedPath,receiptPath,stamps(1),stamps(2),stamps(3));
audit=validate_stage2_final_design(csvPath,metadataPath,developmentPath, ...
    lockPath,claimPath,seedPath,receiptPath);
verifyTrue(testCase,audit.pass);

rewriteAuditTimes(claimPath,seedPath,receiptPath,stamps(2),stamps(1),stamps(3));
verifyError(testCase,@()validate_stage2_final_design(csvPath,metadataPath, ...
    developmentPath,lockPath,claimPath,seedPath,receiptPath),'stage2:Final:Design');
end

function [csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath,T]=fixture(root)
csvPath=fullfile(root,'final_scenarios.csv');
metadataPath=fullfile(root,'final_design_metadata.json');
developmentPath=fullfile(root,'development_scenarios.csv');
lockPath=fullfile(root,'method_lock.json');
claimPath=fullfile(root,'final_test_generation_claim.json');
seedPath=fullfile(root,'final_test_seed_commit.json');
receiptPath=fullfile(root,'final_test_publish_receipt.json');
names={'id','split','config_id','event_id','p_scale','q_scale','zgrid_scale', ...
    'soc0','cdc_scale','r_sag','t_sag','T_sag','r_int','t_int','T_int'};
parts=cell(5,1);strata=["id","grid","load","storage","compound"];
for s=1:5
    id=(950+(s-1)*50+(1:50))';u=((1:50)'-.5)/50;
    p=.85+.3*u;q=.85+.3*mod(u+.31,1);grid=.8+.4*mod(u+.17,1);
    soc=70+20*mod(u+.23,1);cdc=.95+.1*mod(u+.37,1);
    if strata(s)=="grid"||strata(s)=="compound",grid=.55+.15*u;end
    if strata(s)=="load"||strata(s)=="compound"
        p=.65+.13*u;q=1.22+.13*mod(u+.31,1);
    end
    if strata(s)=="storage"||strata(s)=="compound"
        soc=55+10*u;cdc=1.08+.04*mod(u+.37,1);
    end
    rs=.15+.75*mod(u+.019*s,1);ts=.025+.025*mod(u+.11+.013*s,1); ...
        ds=.025+.035*mod(u+.2+.017*s,1);
    di=.02+.02*mod(u+.3,1);gap=.01+.2*(.19-(ts+ds+di)-.01);ti=ts+ds+gap;
    X=[id,id,id,p,q,grid,soc,cdc,rs,ts,ds,zeros(50,1),ti,di];
    A=array2table(X,'VariableNames',names([1,3:end]));
    A=addvars(A,repmat("final_"+strata(s),50,1),'After','id','NewVariableNames','split');
    parts{s}=A;
end
T=vertcat(parts{:});writetable(T,csvPath);
D=T(1,:);D.id=1;D.config_id=1;D.event_id=1;D.split="id_train";
D{1,5:15}=D{1,5:15}+[.01,.02,.03,.04,.005,.01,.001,.001,0,.001,.001];
writetable(D,developmentPath);
lockHash=repmat('a',1,64);modelHash= ...
    '331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31';
lock=struct('artifact_sha256',lockHash);writeJson(lockPath,lock);
checkpoints=repmat({repmat('5',1,64)},5,1);postRule= ...
    'one blind final test; no tuning after unblinding';
m=struct('schema','stage2-blind-final-design-v1','row_count',250, ...
    'split_counts',struct('final_id',50,'final_grid',50,'final_load',50, ...
    'final_storage',50,'final_compound',50),'unique_config_count',250, ...
    'unique_event_count',250,'method_lock_sha256',lockHash, ...
    'formal_model_sha256',modelHash,'formal_system_voltage_v',10000, ...
    'no_performance_filtering',true,'scenario_csv_sha256',localSha(csvPath), ...
    'development_design_sha256',localSha(developmentPath),'system_frequency_hz',50, ...
    'seed_hex',repmat('0',1,64),'created_utc','2026-08-12T00:00:01+00:00', ...
    'proposed_treatment','M_GDRO','selected_nonphysical_baseline','B3_ERM', ...
    'proposed_checkpoint_sha256',{checkpoints}, ...
    'seed_source','system-secure-random-after-method-lock', ...
    'design_algorithm','numpy-pcg64-lhs-independent-context-event-v1', ...
    'config_policy','250 independent configs; 50 per stratum', ...
    'event_policy','250 independent event IDs and vectors','warmup_s',2, ...
    'record_duration_s',.2,'sample_step_s',5e-5, ...
    'matlab_contract',struct('runner','run_stage2_sweep(final_scenarios.csv, final_test)', ...
    'verifier_profile','final','required_success_count',250, ...
    'required_failure_count',0,'retain_engineering_noncompliance',true));
writeJson(metadataPath,m);
snapshot=struct('method_lock_artifact_sha256',lockHash, ...
    'method_lock_file_sha256',localSha(lockPath), ...
    'development_design_sha256',localSha(developmentPath), ...
    'development_design_size_bytes',dir(developmentPath).bytes, ...
    'formal_model_sha256',modelHash,'formal_system_voltage_v',10000, ...
    'system_frequency_hz',50,'proposed_treatment','M_GDRO', ...
    'selected_nonphysical_baseline','B3_ERM', ...
    'proposed_checkpoint_sha256',{checkpoints},'post_lock_rule',postRule);
c=struct('schema','stage2-blind-final-generation-claim-v1', ...
    'claim_id',repmat('c',1,32),'status','claimed', ...
    'claimed_utc','2026-08-12T00:00:00+00:00','target',char(fileparts(csvPath)), ...
    'authorization_snapshot',snapshot);
writeJson(claimPath,c);
s=struct('schema','stage2-blind-final-seed-commit-v1', ...
    'claim_id',c.claim_id,'committed_utc','2026-08-12T00:00:01+00:00', ...
    'seed_hex',m.seed_hex,'seed_source','system-secure-random-after-method-lock', ...
    'authorization_snapshot_sha256',canonicalSha(snapshot), ...
    'generation_claim_sha256',localSha(claimPath));
writeJson(seedPath,s);
r=struct('schema','stage2-blind-final-publish-receipt-v1', ...
    'claim_id',c.claim_id,'status','published', ...
    'published_utc','2026-08-12T00:00:02+00:00','target',char(fileparts(csvPath)), ...
    'scenario_csv_sha256',localSha(csvPath),'metadata_sha256',localSha(metadataPath), ...
    'method_lock_sha256',lockHash,'development_design_sha256',localSha(developmentPath), ...
    'formal_model_sha256',modelHash,'proposed_treatment','M_GDRO', ...
    'selected_nonphysical_baseline','B3_ERM', ...
    'proposed_checkpoint_sha256',{checkpoints},'post_lock_rule',postRule, ...
    'generation_claim_sha256',localSha(claimPath), ...
    'seed_commit_sha256',localSha(seedPath));writeJson(receiptPath,r);
end

function refreshHashes(csvPath,metadataPath,developmentPath,lockPath,claimPath,seedPath,receiptPath) %#ok<INUSD>
m=jsondecode(fileread(metadataPath));m.scenario_csv_sha256=localSha(csvPath);
m.development_design_sha256=localSha(developmentPath);writeJson(metadataPath,m);
r=jsondecode(fileread(receiptPath));r.scenario_csv_sha256=localSha(csvPath); ...
    r.metadata_sha256=localSha(metadataPath);r.development_design_sha256=localSha(developmentPath); ...
    writeJson(receiptPath,r);
end
function stamps=pythonIsoformatFixture(root)
stage2=fileparts(fileparts(mfilename('fullpath')));
python=fullfile(stage2,'.venv_cuda','Scripts','python.exe');
assert(isfile(python),'test fixture requires the registered Python runtime');
script=fullfile(root,'isoformat_fixture.py');fid=fopen(script,'w');
fprintf(fid,['from datetime import datetime, timezone\n' ...
    'for us in (123456, 234567, 345678):\n' ...
    ' print(datetime(2026, 8, 12, 0, 0, 0, us, tzinfo=timezone.utc).isoformat())\n']);
fclose(fid);
[status,out]=system(sprintf('"%s" "%s"',python,script));
assert(status==0,'Python isoformat fixture failed: %s',out);
stamps=string(splitlines(strip(out)));
assert(numel(stamps)==3&&all(contains(stamps,'.'))&&all(endsWith(stamps,'+00:00')), ...
    'Python did not emit the expected ISO UTC fixture');
end
function rewriteAuditTimes(claimPath,seedPath,receiptPath,claimed,committed,published)
c=jsondecode(fileread(claimPath));c.claimed_utc=char(claimed);writeJson(claimPath,c);
s=jsondecode(fileread(seedPath));s.committed_utc=char(committed); ...
    s.generation_claim_sha256=localSha(claimPath);writeJson(seedPath,s);
r=jsondecode(fileread(receiptPath));r.published_utc=char(published); ...
    r.generation_claim_sha256=localSha(claimPath); ...
    r.seed_commit_sha256=localSha(seedPath);writeJson(receiptPath,r);
end
function writeJson(path,value),fid=fopen(path,'w');guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));end
function digest=localSha(path)
md=java.security.MessageDigest.getInstance('SHA-256');fid=fopen(path,'rb');
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
while ~feof(fid),b=fread(fid,1048576,'*uint8');if ~isempty(b),md.update(typecast(b,'int8'));end,end
b=typecast(md.digest(),'uint8');digest=lower(reshape(dec2hex(b,2).',1,[]));
end
function digest=canonicalSha(value)
value=canonicalize(value);raw=unicode2native(jsonencode(value),'UTF-8');
md=java.security.MessageDigest.getInstance('SHA-256');md.update(typecast(uint8(raw),'int8'));
b=typecast(md.digest(),'uint8');digest=lower(reshape(dec2hex(b,2).',1,[]));
end
function value=canonicalize(value)
if isstruct(value)
    value=orderfields(value);
    f=fieldnames(value);for i=1:numel(f),value.(f{i})=canonicalize(value.(f{i}));end
elseif iscell(value)
    for i=1:numel(value),value{i}=canonicalize(value{i});end
end
end
