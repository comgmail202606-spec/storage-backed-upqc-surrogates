function report = verify_stage2_dataset(dataDir, scenarioCsv, options)
%VERIFY_STAGE2_DATASET Generic fail-closed Stage-2 trajectory verifier.
arguments
    dataDir (1,1) string
    scenarioCsv (1,1) string
    options.MaxFailureRate (1,1) double ...
        {mustBeGreaterThanOrEqual(options.MaxFailureRate,0), ...
         mustBeLessThanOrEqual(options.MaxFailureRate,1)} = .05
    options.ExpectedModelSha256 (1,1) string = ...
        "331d022b30cd91b3264851b1fd47d5d2e61a021d3d7fe5257eeb9dc218d59b31"
    options.Profile (1,1) string {mustBeMember(options.Profile, ...
        ["generic","development","final"])} = "generic"
    options.FinalArtifacts (1,1) struct = struct()
end
dataDir=absolutePath(dataDir); scenarioCsv=absolutePath(scenarioCsv);
assert(isfolder(dataDir),'stage2:Dataset:MissingData','Missing data directory.');
assert(isfile(scenarioCsv),'stage2:Dataset:MissingCsv','Missing scenario CSV.');
design=readtable(scenarioCsv,'TextType','string');
validateDesignSchema(design);
[profileProblems,finalAudit]=validateProfile(design,scenarioCsv,options.Profile, ...
    options.ExpectedModelSha256,options.MaxFailureRate,options.FinalArtifacts);
indexPath=fullfile(dataDir,'index.csv');
shardProblems=rebuildShards(dataDir,indexPath);
assert(isfile(indexPath),'stage2:Dataset:MissingIndex','No index exists.');
index=readtable(indexPath,'TextType','string');
problems=[profileProblems(:);shardProblems(:)];

requiredIndex={'id','split','status','n_points'};
if ~all(ismember(requiredIndex,index.Properties.VariableNames))
    problems(end+1)="Index is missing required columns.";
    report=finishReport(); writeProfileReport(report); return
end
if options.Profile=="final"
    problems=[problems;validateFinalIndex(index,design)];
end
if height(index)~=height(design) || numel(unique(index.id))~=height(index) || ...
        ~isequal(sort(index.id),sort(design.id))
    problems(end+1)="Index IDs do not exactly match scenario CSV IDs.";
end
if any(~ismember(index.status,["ok","fail"]))
    problems(end+1)="Index status must be exactly ok or fail.";
end
successMask=index.status=="ok"; failureMask=index.status=="fail";
failureCount=sum(failureMask); failureRate=failureCount/height(design);
if failureRate>options.MaxFailureRate+eps
    problems(end+1)=sprintf("Failure rate %.6f exceeds %.6f.", ...
        failureRate,options.MaxFailureRate);
end
if any(index.n_points(successMask)~=4001)
    problems(end+1)="Successful rows must report 4001 points.";
end
if any(index.n_points(failureMask)~=0)
    problems(end+1)="Failed rows must report zero points.";
end
for i=1:height(index)
    p=fullfile(dataDir,sprintf('scenario_%04d.mat',index.id(i)));
    if index.status(i)=="ok" && ~isfile(p)
        problems(end+1)=sprintf("OK ID %d has no MAT file.",index.id(i));
    elseif index.status(i)=="fail" && isfile(p)
        problems(end+1)=sprintf("Failed ID %d unexpectedly has a MAT file.",index.id(i));
    end
end
matFiles=dir(fullfile(dataDir,'scenario_*.mat'));
actualIds=zeros(numel(matFiles),1); malformed=false(numel(matFiles),1);
for i=1:numel(matFiles)
    tok=regexp(matFiles(i).name,'^scenario_(\d+)\.mat$','tokens','once');
    if isempty(tok),malformed(i)=true;else,actualIds(i)=str2double(tok{1});end
end
if any(malformed) || any(~ismember(actualIds,design.id))
    problems(end+1)="Dataset directory contains extra/malformed scenario MAT files.";
end

csvHash=sha256File(scenarioCsv); verified=0; noncompliant=0;
noncompliantBySplit=zeros(numel(unique(design.split)),1);
splitNames=unique(design.split,'stable');
for i=1:height(index)
    if index.status(i)~="ok",continue,end
    id=index.id(i); row=design(design.id==id,:);
    if height(row)~=1,problems(end+1)=sprintf("ID %d design lookup failed.",id);continue,end
    try
        d=load(fullfile(dataDir,sprintf('scenario_%04d.mat',id)));
        verifyOne(d,row,csvHash,options.ExpectedModelSha256,options.Profile);
        labels=recomputeLabels(d,row);
        if ~labels.pre_event_physical
            error('stage2:Dataset:PreEvent','pre-event state is not physically valid');
        end
        isNoncompliant=~(labels.voltage_window_ok && labels.dc_window_ok && ...
            labels.soc_window_ok);
        noncompliant=noncompliant+isNoncompliant;
        s=find(splitNames==row.split,1); noncompliantBySplit(s)= ...
            noncompliantBySplit(s)+isNoncompliant;
        verified=verified+1;
    catch ME
        problems(end+1)=sprintf("ID %d: %s",id,ME.message);
    end
end

strata=struct();
for i=1:numel(splitNames)
    name=char(splitNames(i)); dmask=design.split==splitNames(i);
    ids=design.id(dmask); imask=ismember(index.id,ids);
    strata.(name)=struct('design_count',sum(dmask), ...
        'success_count',sum(index.status(imask)=="ok"), ...
        'failure_count',sum(index.status(imask)=="fail"), ...
        'engineering_noncompliance_count',noncompliantBySplit(i));
end
report=struct('schema','stage2-dataset-report-v1','pass',isempty(problems), ...
    'design_count',height(design),'index_count',height(index), ...
    'success_count',sum(successMask),'failure_count',failureCount, ...
    'failure_rate',failureRate,'max_failure_rate',options.MaxFailureRate, ...
    'verified_file_count',verified, ...
    'engineering_noncompliance_count',noncompliant,'strata',strata, ...
    'problem_count',numel(problems),'problems',{cellstr(problems)}, ...
    'scenario_csv_sha256',csvHash, ...
    'expected_model_sha256',char(options.ExpectedModelSha256), ...
    'verified_utc',char(datetime('now','TimeZone','UTC', ...
    'Format','yyyy-MM-dd''T''HH:mm:ss.SSSXXX')));
if options.Profile=="final"
    report.index_sha256=sha256File(indexPath);
    report.trajectory_inventory=trajectoryInventory(dataDir,index);
    report.final_profile_contract=finalProfileContract(finalAudit);
    if report.pass
        writeJsonAtomic(fullfile(dataDir,'final_report.json'),report);
    end
else
    writeJsonAtomic(fullfile(dataDir,'dataset_report.json'),report);
    if options.Profile=="development"
        writeJsonAtomic(fullfile(dataDir,'development_report.json'),report);
    end
end
fprintf('Stage-2 dataset gate: pass=%d success=%d failure=%d problems=%d.\n', ...
    report.pass,report.success_count,report.failure_count,report.problem_count);

    function result=finishReport()
        result=struct('schema','stage2-dataset-report-v1','pass',false, ...
            'design_count',height(design),'index_count',height(index), ...
            'success_count',0,'failure_count',0,'failure_rate',NaN, ...
            'max_failure_rate',options.MaxFailureRate,'verified_file_count',0, ...
            'engineering_noncompliance_count',0,'strata',struct(), ...
            'problem_count',numel(problems),'problems',{cellstr(problems)});
    end
    function writeProfileReport(result)
        if options.Profile=="final"
            result.final_profile_contract=finalProfileContract(finalAudit);
        else
            writeJsonAtomic(fullfile(dataDir,'dataset_report.json'),result);
        end
        if options.Profile=="development"
            writeJsonAtomic(fullfile(dataDir,'development_report.json'),result);
        end
    end
end

function problems=validateFinalIndex(index,design)
% Final publication indexes are authenticated copies of the full design,
% not merely lists of trajectory IDs.  Keep this ordered contract aligned
% with Assert-IndexRowsMatchDesign in launch_stage2_final.ps1.
expected={'id','split','config_id','event_id','p_scale','q_scale', ...
    'zgrid_scale','soc0','cdc_scale','r_sag','t_sag','T_sag','r_int', ...
    't_int','T_int','status','sim_seconds','n_points','message'};
problems=strings(0,1);
if ~isequal(index.Properties.VariableNames,expected)
    problems(end+1)="Final index must contain the exact ordered 19-column contract.";
    return
end
if height(index)~=height(design)||numel(unique(index.id))~=height(index)
    problems(end+1)="Final index row identities are not one-to-one with the design.";
    return
end
[found,location]=ismember(index.id,design.id);
if ~all(found)
    problems(end+1)="Final index contains an ID absent from the authenticated design.";
    return
end
registered=design(location,:);
if any(index.split~=registered.split)|| ...
        any(index.config_id~=registered.config_id)|| ...
        any(index.event_id~=registered.event_id)
    problems(end+1)="Final index split/config/event identity differs from the design.";
end
numericDesign={'p_scale','q_scale','zgrid_scale','soc0','cdc_scale', ...
    'r_sag','t_sag','T_sag','r_int','t_int','T_int'};
for i=1:numel(numericDesign)
    name=numericDesign{i}; actual=index.(name); expectedValue=registered.(name);
    if ~isnumeric(actual)||~isnumeric(expectedValue)|| ...
            any(~isfinite(actual))||any(abs(double(actual)-double(expectedValue))>1e-12)
        problems(end+1)="Final index design value differs: "+name;
    end
end
if ~isnumeric(index.sim_seconds)||any(~isfinite(index.sim_seconds))|| ...
        any(index.sim_seconds<0)
    problems(end+1)="Final index sim_seconds must be finite and nonnegative.";
end
if ~isnumeric(index.n_points)||any(~isfinite(index.n_points))|| ...
        any(index.n_points~=fix(index.n_points))
    problems(end+1)="Final index n_points must contain finite integers.";
end
message=string(index.message);
blank=ismissing(message)|strlength(strtrim(message))==0;
if any(index.status=="ok"&~blank)||any(index.status=="fail"&blank)
    problems(end+1)="Final index message must be blank on success and nonblank on failure.";
end
end

function verifyOne(d,row,csvHash,modelHash,profile)
required={'t','v_pu','v_dc','soc','v_src_pu','sag_flag','int_flag', ...
    'theta_event','plant_context','input_combined','actual_parameter_values', ...
    'engineering_labels','meta'};
assert(all(isfield(d,required)),'missing required MAT variables');
signals={'t','v_pu','v_dc','soc','v_src_pu','sag_flag','int_flag'};
for j=1:numel(signals)
    x=d.(signals{j}); assert(iscolumn(x)&&numel(x)==4001, ...
        '%s must be a 4001-sample column vector',signals{j});
end
assert(isequal(d.t,(0:4000)'*5e-5),'time grid is not exact');
assert(all(isfinite([d.t;d.v_pu;d.v_dc;d.soc;d.v_src_pu; ...
    d.sag_flag;d.int_flag])),'trajectory contains non-finite values');
event=row{1,{'r_sag','t_sag','T_sag','r_int','t_int','T_int'}};
context=row{1,{'p_scale','q_scale','zgrid_scale','soc0','cdc_scale'}};
if profile=="final"
    assert(isfield(d,'sag_flag_raw')&&isfield(d,'int_flag_raw')&& ...
        iscolumn(d.sag_flag_raw)&&iscolumn(d.int_flag_raw)&& ...
        numel(d.sag_flag_raw)==4001&&numel(d.int_flag_raw)==4001&& ...
        all(isfinite([d.sag_flag_raw;d.int_flag_raw])), ...
        'raw Simulink event flags are missing or invalid');
    assert(isfield(d.meta,'event_flag_source')&& ...
        strcmp(d.meta.event_flag_source,'design-grid-derived-[start,end)'), ...
        'canonical event flag source metadata differs');
    assert(all(ismember(d.sag_flag,[0,1]))&&all(ismember(d.int_flag,[0,1])), ...
        'event flags must be binary');
    storedEvent=double(d.theta_event(:)');
    expectedSag=double(d.t>=storedEvent(2)&d.t<storedEvent(2)+storedEvent(3));
    expectedInt=double(d.t>=storedEvent(5)&d.t<storedEvent(5)+storedEvent(6));
    assert(isequal(d.sag_flag,expectedSag)&&isequal(d.int_flag,expectedInt), ...
        'event flags differ from the authenticated design time windows');
    verifyPhysicalDisturbance(d,row);
end
assert(equalTol(d.theta_event,event)&&equalTol(d.plant_context,context)&& ...
    equalTol(d.input_combined,[event,context]),'stored input differs from CSV');
mapped=stage2_parameter_map(row);
mapped=orderfields(mapped);
assert(structEqual(d.actual_parameter_values,mapped), ...
    'top-level parameter map differs');
assert(structEqual(d.meta.actual_parameter_values,mapped), ...
    'metadata parameter map differs');
requiredMeta={'id','split','config_id','event_id','warmup_s', ...
    'record_duration_s','sample_step_s','model_sha256_before', ...
    'model_sha256_after','scenario_csv_sha256','actual_parameter_values'};
assert(all(isfield(d.meta,requiredMeta)),'metadata is incomplete');
assert(d.meta.id==row.id && string(d.meta.split)==row.split && ...
    d.meta.config_id==row.config_id && d.meta.event_id==row.event_id, ...
    'metadata identity differs from CSV');
assert(d.meta.warmup_s==2 && d.meta.record_duration_s==.2 && ...
    d.meta.sample_step_s==5e-5,'metadata time contract differs');
assert(strcmp(d.meta.scenario_csv_sha256,csvHash),'CSV hash differs');
assert(strcmp(d.meta.model_sha256_before,d.meta.model_sha256_after)&& ...
    strcmp(d.meta.model_sha256_before,modelHash),'model hash differs');
labels=recomputeLabels(d,row);
assert(labelsEqual(d.engineering_labels,labels),'saved labels differ from raw data');
end

function verifyPhysicalDisturbance(d,row)
margin=.001;
t=d.t;v=d.v_src_pu;
sag=t>=row.t_sag+margin&t<row.t_sag+row.T_sag-margin;
interruption=t>=row.t_int+margin&t<row.t_int+row.T_int-margin;
outside=(t<row.t_sag-margin)| ...
    (t>=row.t_sag+row.T_sag+margin&t<row.t_int-margin)| ...
    (t>=row.t_int+row.T_int+margin);
assert(any(sag)&&any(interruption)&&any(outside), ...
    'disturbance validation windows are empty');
% A 1 ms guard exceeds the 0.505 ms moving-average window in the producer.
% Real development traces then have <0.009 pu worst-case plateau error; 0.02
% retains numerical margin while rejecting absent or materially wrong events.
assert(max(abs(v(sag)-row.r_sag))<=.02&& ...
    max(abs(v(interruption)-row.r_int))<=.02&& ...
    max(abs(v(outside)-1))<=.02, ...
    'source-voltage trace does not realize the authenticated disturbances');
end


function labels=recomputeLabels(d,row)
pre=d.t<min(row.t_sag,row.t_int);
labels=struct('pre_event_physical',any(pre)&& ...
    all(isfinite([d.v_pu(pre);d.v_dc(pre);d.soc(pre)]))&& ...
    all(d.v_pu(pre)>.5&d.v_pu(pre)<1.5)&&all(d.v_dc(pre)>100&d.v_dc(pre)<2500)&& ...
    all(d.soc(pre)>=0&d.soc(pre)<=100), ...
    'voltage_window_ok',all(d.v_pu>=.85&d.v_pu<=1.15), ...
    'dc_window_ok',all(d.v_dc>100&d.v_dc<2500), ...
    'soc_window_ok',all(d.soc>=0&d.soc<=100));
end

function tf=labelsEqual(a,b)
f=fieldnames(b);tf=isstruct(a)&&isequal(sort(fieldnames(a)),sort(f));
for i=1:numel(f),tf=tf&&islogical(a.(f{i}))&&isscalar(a.(f{i}))&& ...
        isequal(a.(f{i}),b.(f{i}));end
end
function tf=equalTol(a,b),tf=isnumeric(a)&&isequal(size(a),size(b))&& ...
    all(abs(double(a(:))-double(b(:)))<=1e-12);end
function tf=structEqual(a,b)
f=fieldnames(b);tf=isstruct(a)&&all(ismember(f,fieldnames(a)));
for i=1:numel(f)
    field=f{i};
    av=a.(field); bv=b.(field);
    tf=tf&&isnumeric(av)&&isnumeric(bv)&&isscalar(av)&&isscalar(bv)&& ...
        all(abs(double(av)-double(bv))<=1e-12*max(1,abs(double(bv))));
end
end

function validateDesignSchema(T)
required={'id','split','config_id','event_id','p_scale','q_scale', ...
    'zgrid_scale','soc0','cdc_scale','r_sag','t_sag','T_sag','r_int','t_int','T_int'};
assert(isequal(T.Properties.VariableNames,required),'stage2:Dataset:Schema', ...
    'Scenario CSV must contain exact ordered 15-column schema.');
assert(numel(unique(T.id))==height(T)&&all(isfinite(T{:,setdiff(required,{'split'})}),'all'), ...
    'stage2:Dataset:Values','Scenario IDs/numeric values are invalid.');
end

function [problems,finalAudit]=validateProfile(T,csvPath,profile,modelHash, ...
        maxFailureRate,finalArtifacts)
problems=strings(0,1);
finalAudit=struct();
if profile=="final"
    if maxFailureRate~=0
        problems(end+1)="Final profile requires MaxFailureRate exactly zero.";
    end
    expectedFields={'DesignMetadata','DevelopmentDesign','MethodLock', ...
        'GenerationClaim','SeedCommit','PublishReceipt'};
    if ~isequal(sort(fieldnames(finalArtifacts)),sort(expectedFields'))
        problems(end+1)="FinalArtifacts must contain the exact registered six paths.";
        return
    end
    try
        finalAudit=validate_stage2_final_design(csvPath, ...
            string(finalArtifacts.DesignMetadata),string(finalArtifacts.DevelopmentDesign), ...
            string(finalArtifacts.MethodLock),string(finalArtifacts.GenerationClaim), ...
            string(finalArtifacts.SeedCommit),string(finalArtifacts.PublishReceipt));
        if ~strcmp(finalAudit.formal_model_sha256,modelHash)
            problems(end+1)="Final design formal-model hash differs.";
        end
    catch ME
        problems(end+1)="Final design audit failed: "+string(ME.message);
    end
    return
end
if profile~="development",return,end
registeredCsvHash='f18d6bfa3a7e3890cabe368877c0843900f97771fff6edbcd18adb02d614946f';
if maxFailureRate>.05
    problems(end+1)="Development profile forbids a failure threshold above 5%.";
end

expectedCounts=struct('id_train',400,'id_val',100,'calib_id',50, ...
    'calib_grid',50,'calib_load',50,'calib_storage',50, ...
    'calib_compound',50,'dev_id',40,'dev_grid',40,'dev_load',40, ...
    'dev_storage',40,'dev_compound',40);
if height(T)~=950,problems(end+1)="Development profile requires exactly 950 rows.";end
names=fieldnames(expectedCounts);
for i=1:numel(names)
    if sum(T.split==names{i})~=expectedCounts.(names{i})
        problems(end+1)="Development split count differs: "+names{i};
    end
end
if numel(unique(T.config_id))~=575
    problems(end+1)="Development profile requires 575 unique configurations.";
end
if height(unique(T(:,5:9),'rows'))~=575
    problems(end+1)="Development profile requires 575 unique context vectors.";
end
for id=unique(T.config_id)'
    if height(unique(T(T.config_id==id,5:9),'rows'))~=1
        problems(end+1)="A configuration ID maps to multiple context vectors.";break
    end
end
train=T(T.split=="id_train",:); val=T(T.split=="id_val",:);
if numel(unique(train.config_id))~=100 || ...
        any(accumarray(train.config_id,1)~=4)
    problems(end+1)="ID train must be 100 configurations x 4 scenarios.";
end
if numel(unique(val.config_id))~=25 || ...
        any(accumarray(val.config_id-min(val.config_id)+1,1)~=4)
    problems(end+1)="ID validation must be 25 configurations x 4 scenarios.";
end
for i=1:numel(names)
    if startsWith(names{i},'calib_')||startsWith(names{i},'dev_')
        r=T(T.split==names{i},:);
        if numel(unique(r.config_id))~=height(r)
            problems(end+1)="Calibration/development strata require one scenario per configuration.";break
        end
    end
end
if numel(unique(T.event_id))~=950 || height(unique(T(:,10:15),'rows'))~=950
    problems(end+1)="Development profile requires 950 unique events.";
end
for id=unique(T.config_id)'
    if numel(unique(T.split(T.config_id==id)))~=1
        problems(end+1)="Configuration IDs cross splits.";break
    end
end
for id=unique(T.event_id)'
    if numel(unique(T.split(T.event_id==id)))~=1
        problems(end+1)="Event IDs cross splits.";break
    end
end
if any(T.t_sag<.025|T.T_sag<.025|T.T_int<.02| ...
        T.t_sag+T.T_sag+.01>T.t_int|T.t_int+T.T_int>.19)
    problems(end+1)="Development event timing contract differs.";
end
if ~profileRangesOk(T),problems(end+1)="Development context range/stratum contract differs.";end
metaPath=fullfile(fileparts(csvPath),'development_design_metadata.json');
if ~isfile(metaPath)
    problems(end+1)="Development metadata file is missing.";
else
    m=jsondecode(fileread(metaPath)); csvHash=sha256File(csvPath);
    required={'schema','row_count','split_counts','fixed_seeds', ...
        'scenario_csv_sha256','preregistered_csv_sha256', ...
        'formal_model_sha256','unique_config_count', ...
        'unique_event_count','config_policy','event_policy'};
    if ~all(isfield(m,required))
        problems(end+1)="Development metadata is incomplete.";
    else
        if ~strcmp(csvHash,registeredCsvHash)|| ...
                ~strcmp(m.scenario_csv_sha256,registeredCsvHash)|| ...
                ~strcmp(m.preregistered_csv_sha256,registeredCsvHash)|| ...
                ~strcmp(m.formal_model_sha256,modelHash)||m.row_count~=950|| ...
                m.unique_config_count~=575||m.unique_event_count~=950
            problems(end+1)="Development metadata hashes/counts are not self-consistent.";
        end
        for i=1:numel(names)
            if ~isfield(m.split_counts,names{i})|| ...
                    m.split_counts.(names{i})~=expectedCounts.(names{i})
                problems(end+1)="Development metadata split counts differ.";break
            end
        end
    end
end
end

function contract=finalProfileContract(audit)
contract=struct('profile','final','required_success_count',250, ...
    'required_failure_count',0,'required_problem_count',0, ...
    'required_count_per_stratum',50,'independent_config_count',250, ...
    'independent_event_count',250,'design_metadata_verified',false, ...
    'generation_claim_verified',false,'method_lock_verified',false, ...
    'final_design_metadata_sha256','','generation_claim_sha256','', ...
    'seed_commit_sha256','','publish_receipt_sha256','', ...
    'method_lock_artifact_sha256','','formal_model_sha256','');
if isempty(fieldnames(audit)),return,end
contract.design_metadata_verified=true;
contract.generation_claim_verified=true;
contract.method_lock_verified=true;
contract.final_design_metadata_sha256=audit.final_design_metadata_sha256;
contract.generation_claim_sha256=audit.generation_claim_sha256;
contract.seed_commit_sha256=audit.seed_commit_sha256;
contract.publish_receipt_sha256=audit.publish_receipt_sha256;
contract.method_lock_artifact_sha256=audit.method_lock_sha256;
contract.formal_model_sha256=audit.formal_model_sha256;
end

function ok=profileRangesOk(T)
ok=true;
for s=unique(T.split)'
    r=T(T.split==s,:);
    if startsWith(s,"id_")||s=="calib_id"||s=="dev_id"
        ok=ok&&all(r.p_scale>=.85&r.p_scale<=1.15&r.q_scale>=.85&r.q_scale<=1.15& ...
            r.zgrid_scale>=.8&r.zgrid_scale<=1.2&r.soc0>=70&r.soc0<=90& ...
            r.cdc_scale>=.95&r.cdc_scale<=1.05);
    elseif endsWith(s,"grid")
        ok=ok&&all(outerRange(r.zgrid_scale,.55,.70,1.5,1.8))&& ...
            all(r.p_scale>=.85&r.p_scale<=1.15&r.q_scale>=.85&r.q_scale<=1.15& ...
            r.soc0>=70&r.soc0<=90&r.cdc_scale>=.95&r.cdc_scale<=1.05);
    elseif endsWith(s,"load")
        ok=ok&&all(outerRange(r.p_scale,.65,.78,1.22,1.35)& ...
            outerRange(r.q_scale,.65,.78,1.22,1.35))&& ...
            all(r.zgrid_scale>=.8&r.zgrid_scale<=1.2&r.soc0>=70&r.soc0<=90& ...
            r.cdc_scale>=.95&r.cdc_scale<=1.05);
    elseif endsWith(s,"storage")
        ok=ok&&all(outerRange(r.soc0,55,65,92,95)& ...
            outerRange(r.cdc_scale,.88,.92,1.08,1.12))&& ...
            all(r.p_scale>=.85&r.p_scale<=1.15&r.q_scale>=.85&r.q_scale<=1.15& ...
            r.zgrid_scale>=.8&r.zgrid_scale<=1.2);
    else
        ok=ok&&all(outerRange(r.p_scale,.65,.78,1.22,1.35)& ...
            outerRange(r.q_scale,.65,.78,1.22,1.35)& ...
            outerRange(r.zgrid_scale,.55,.70,1.5,1.8)& ...
            outerRange(r.soc0,55,65,92,95)& ...
            outerRange(r.cdc_scale,.88,.92,1.08,1.12));
    end
end
end
function tf=outerRange(x,a,b,c,d),tf=(x>=a&x<=b)|(x>=c&x<=d);end

function problems=rebuildShards(dataDir,indexPath)
files=dir(fullfile(dataDir,'index_shard_*_of_*.csv'));problems=strings(0,1);
if isempty(files),return,end
idx=zeros(numel(files),1);count=zeros(numel(files),1);
for i=1:numel(files)
    tok=regexp(files(i).name,'^index_shard_(\d+)_of_(\d+)\.csv$','tokens','once');
    if isempty(tok),problems(end+1)="Malformed shard filename.";continue,end
    idx(i)=str2double(tok{1});count(i)=str2double(tok{2});
end
c=unique(count(count>0));
if numel(c)~=1||~isequal(sort(idx)',1:c)
    problems(end+1)="Shard indexes must declare one complete 1..N set.";return
end
parts=cell(numel(files),1);
for i=1:numel(files),parts{i}=readtable(fullfile(files(i).folder,files(i).name), ...
        'TextType','string');end
index=sortrows(vertcat(parts{:}),'id');
if numel(unique(index.id))~=height(index)
    problems(end+1)="Shard indexes contain duplicate IDs.";return
end
temp=string(indexPath)+".tmp."+string(char(java.util.UUID.randomUUID))+".csv";
guard=onCleanup(@()deleteIfExists(temp)); %#ok<NASGU>
writetable(index,temp,'FileType','text');[ok,msg]=movefile(temp,indexPath,'f');
assert(ok,'stage2:Dataset:AtomicIndex','Atomic index replace failed: %s',msg);
end
function deleteIfExists(p),if isfile(p),delete(p);end,end
function p=absolutePath(p),p=string(java.io.File(char(p)).getCanonicalPath());end
function writeJsonAtomic(p,v)
temporary=string(p)+".tmp."+string(char(java.util.UUID.randomUUID));
guard=onCleanup(@()deleteIfExists(temporary)); %#ok<NASGU>
fid=fopen(temporary,'w');assert(fid>0,'stage2:Dataset:ReportWrite','Cannot write report.');
fileGuard=onCleanup(@()closeIfOpen(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(v,PrettyPrint=true));fclose(fid);
[ok,message]=movefile(temporary,p,'f');
assert(ok,'stage2:Dataset:ReportWrite','Atomic report publish failed: %s',message);
end
function closeIfOpen(fid),if any(fopen('all')==fid),fclose(fid);end,end
function inventory=trajectoryInventory(dataDir,index)
ok=sortrows(index(index.status=="ok",:),'id');
inventory=repmat(struct('id',0,'filename','','sha256',''),height(ok),1);
for i=1:height(ok)
    name=sprintf('scenario_%04d.mat',ok.id(i));
    inventory(i)=struct('id',ok.id(i),'filename',name, ...
        'sha256',sha256File(fullfile(dataDir,name)));
end
end
function digest=sha256File(path)
md=java.security.MessageDigest.getInstance('SHA-256');fid=fopen(path,'rb');
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
while ~feof(fid),b=fread(fid,1048576,'*uint8');if ~isempty(b),md.update(typecast(b,'int8'));end,end
b=typecast(md.digest(),'uint8');digest=lower(reshape(dec2hex(b,2).',1,[]));
end
