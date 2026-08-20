function tests = test_verify_stage2_dataset
% Generic verifier fixture: valid data, retained noncompliance, tamper/failure.
tests = functiontests(localfunctions);
end

function testTrustedFixtureAndFailureAccounting(testCase)
root = string(tempname); mkdir(root);
guard = onCleanup(@() rmdir(root,'s')); %#ok<NASGU>
[csvPath,~,design] = prepare_stage2_development(root);
design = design(1:20,:); % compact fixture; generic expected IDs come from CSV
writetable(design, csvPath);
csvHash = localSha(csvPath);
index = makeIndex(design);
writetable(index, fullfile(root,'index.csv'));
for i=1:height(design), writeMat(root,design(i,:),csvHash,false); end
report = verify_stage2_dataset(root,csvPath,MaxFailureRate=.05);
if ~report.pass, fprintf('%s\n', report.problems{:}); end
verifyTrue(testCase,report.pass);

% Engineering noncompliance is reported and retained, never a gate failure.
writeMat(root,design(1,:),csvHash,true);
report = verify_stage2_dataset(root,csvPath,MaxFailureRate=.05);
verifyTrue(testCase,report.pass);
verifyEqual(testCase,report.engineering_noncompliance_count,1);

% One declared infrastructure failure in 20 (5%) is allowed and must lack MAT.
delete(fullfile(root,'scenario_0001.mat'));
index.status(1)="fail"; index.n_points(1)=0;
writetable(index,fullfile(root,'index.csv'));
report=verify_stage2_dataset(root,csvPath,MaxFailureRate=.05);
verifyTrue(testCase,report.pass);
verifyEqual(testCase,report.failure_count,1);

% A second failure crosses 5%; failed files may not remain.
delete(fullfile(root,'scenario_0002.mat'));
index.status(2)="fail"; index.n_points(2)=0;
writetable(index,fullfile(root,'index.csv'));
report=verify_stage2_dataset(root,csvPath,MaxFailureRate=.05);
verifyFalse(testCase,report.pass);

% Raw/metadata/context trust boundary catches tampering.
index=makeIndex(design); writetable(index,fullfile(root,'index.csv'));
writeMat(root,design(1,:),csvHash,false); writeMat(root,design(2,:),csvHash,false);
p=fullfile(root,'scenario_0001.mat'); d=load(p); d.plant_context(1)=999;
save(p,'-struct','d','-v7');
report=verify_stage2_dataset(root,csvPath,MaxFailureRate=.05);
verifyFalse(testCase,report.pass);

% Development profile is fail-closed and rejects the compact fixture.
report=verify_stage2_dataset(root,csvPath,Profile="development",MaxFailureRate=.05);
verifyFalse(testCase,report.pass);
verifyTrue(testCase,isfile(fullfile(root,'development_report.json')));
end

function index=makeIndex(d)
status=repmat("ok",height(d),1); n_points=repmat(4001,height(d),1);
message=repmat("",height(d),1);
index=table(d.id,d.split,status,n_points,message,'VariableNames', ...
    {'id','split','status','n_points','message'});
end

function writeMat(root,sc,csvHash,noncompliant)
t=(0:4000)'*5e-5; v_pu=ones(size(t)); if noncompliant, v_pu(end)=.8; end
v_dc=1200*ones(size(t)); soc=sc.soc0*ones(size(t)); v_src_pu=ones(size(t));
sag_flag=zeros(size(t)); int_flag=zeros(size(t));
theta_event=sc{1,{'r_sag','t_sag','T_sag','r_int','t_int','T_int'}};
plant_context=sc{1,{'p_scale','q_scale','zgrid_scale','soc0','cdc_scale'}};
input_combined=[theta_event,plant_context]; actual_parameter_values=stage2_parameter_map(sc);
actual_parameter_values=orderfields(actual_parameter_values);
engineering_labels=struct('pre_event_physical',true, ...
    'voltage_window_ok',~noncompliant,'dc_window_ok',true,'soc_window_ok',true);
h='331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31';
meta=struct('id',sc.id,'split',char(sc.split),'config_id',sc.config_id, ...
    'event_id',sc.event_id,'warmup_s',2,'record_duration_s',.2, ...
    'sample_step_s',5e-5,'model_sha256_before',h,'model_sha256_after',h, ...
    'scenario_csv_sha256',csvHash,'actual_parameter_values',actual_parameter_values);
save(fullfile(root,sprintf('scenario_%04d.mat',sc.id)), ...
    't','v_pu','v_dc','soc','v_src_pu','sag_flag','int_flag','theta_event', ...
    'plant_context','input_combined','actual_parameter_values', ...
    'engineering_labels','meta','-v7');
end

function digest=localSha(path)
md=java.security.MessageDigest.getInstance('SHA-256'); fid=fopen(path,'rb');
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
while ~feof(fid), b=fread(fid,1048576,'*uint8'); if ~isempty(b),md.update(typecast(b,'int8'));end,end
b=typecast(md.digest(),'uint8'); digest=lower(reshape(dec2hex(b,2).',1,[]));
end
