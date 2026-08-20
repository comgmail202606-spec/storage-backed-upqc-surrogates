function [design, seeds] = design_stage2_development()
%DESIGN_STAGE2_DEVELOPMENT Fixed 950-row Gate-B scenario design.
% Uses an in-file deterministic Latin hypercube implementation only.
spec = { ...
    "id_train",       100, 4, "id",       17011; ...
    "id_val",          25, 4, "id",       17021; ...
    "calib_id",        50, 1, "id",       17031; ...
    "calib_grid",      50, 1, "grid",     17041; ...
    "calib_load",      50, 1, "load",     17051; ...
    "calib_storage",   50, 1, "storage",  17061; ...
    "calib_compound",  50, 1, "compound", 17071; ...
    "dev_id",          40, 1, "id",       17081; ...
    "dev_grid",        40, 1, "grid",     17091; ...
    "dev_load",        40, 1, "load",     17101; ...
    "dev_storage",     40, 1, "storage",  17111; ...
    "dev_compound",    40, 1, "compound", 17121};
seeds = cell2struct(num2cell(cell2mat(spec(:,5))), cellstr(spec(:,1)), 1);

parts = cell(size(spec,1),1); configOffset = 0; eventOffset = 0; rowOffset = 0;
for i = 1:size(spec,1)
    name = spec{i,1}; nConfig = spec{i,2}; nEvent = spec{i,3};
    stratum = spec{i,4}; seed = spec{i,5};
    contexts = makeContexts(nConfig, stratum, seed);
    events = makeEvents(nConfig*nEvent, seed + 40000);
    rows = zeros(nConfig*nEvent, 13); k = 0;
    for c = 1:nConfig
        for e = 1:nEvent
            k = k + 1;
            rows(k,:) = [configOffset+c,eventOffset+k,contexts(c,:),events(k,:)];
        end
    end
    T = array2table(rows,'VariableNames',{'config_id','event_id', ...
        'p_scale','q_scale','zgrid_scale','soc0','cdc_scale', ...
        'r_sag','t_sag','T_sag','r_int','t_int','T_int'});
    T = addvars(T,(rowOffset+(1:height(T)))',repmat(name,height(T),1), ...
        'Before','config_id','NewVariableNames',{'id','split'});
    parts{i}=T; configOffset=configOffset+nConfig;
    eventOffset=eventOffset+height(T); rowOffset=rowOffset+height(T);
end
design = vertcat(parts{:});
end

function z = makeContexts(n, stratum, seed)
u = deterministicLhs(n,5,seed);
idLo=[.85,.85,.8,70,.95]; idHi=[1.15,1.15,1.2,90,1.05];
z = idLo + u.*(idHi-idLo);
switch stratum
    case "grid"
        z(:,3)=outer(u(:,3),.55,.70,1.5,1.8);
    case "load"
        z(:,1)=outer(u(:,1),.65,.78,1.22,1.35);
        z(:,2)=outer(u(:,2),.65,.78,1.22,1.35);
    case "storage"
        z(:,4)=outer(u(:,4),55,65,92,95);
        z(:,5)=outer(u(:,5),.88,.92,1.08,1.12);
    case "compound"
        z(:,1)=outer(u(:,1),.65,.78,1.22,1.35);
        z(:,2)=outer(u(:,2),.65,.78,1.22,1.35);
        z(:,3)=outer(u(:,3),.55,.70,1.5,1.8);
        z(:,4)=outer(u(:,4),55,65,92,95);
        z(:,5)=outer(u(:,5),.88,.92,1.08,1.12);
end
end

function x = outer(u,lo1,hi1,lo2,hi2)
x=zeros(size(u)); low=u<.5;
x(low)=lo1+(u(low)*2)*(hi1-lo1);
x(~low)=lo2+((u(~low)-.5)*2)*(hi2-lo2);
end

function e = makeEvents(n, seed)
u=deterministicLhs(n,5,seed);
rSag=.15+.75*u(:,1); tSag=.025+.025*u(:,2); durSag=.025+.035*u(:,3);
durInt=.02+.02*u(:,4); maxGap=.19-(tSag+durSag+durInt);
gap=.01+u(:,5).*max(0,maxGap-.01); tInt=tSag+durSag+gap;
e=[rSag,tSag,durSag,zeros(n,1),tInt,durInt];
end

function u = deterministicLhs(n,d,seed)
stream=RandStream('mt19937ar','Seed',seed); u=zeros(n,d);
for j=1:d
    perm=randperm(stream,n); jitter=rand(stream,n,1);
    u(:,j)=((perm(:)-1)+jitter)/n;
end
end
