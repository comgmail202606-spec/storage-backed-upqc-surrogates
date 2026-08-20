function tests = test_stage2_development_design
% Pre-registered count/range/disjointness contracts for Gate-B design.
tests = functiontests(localfunctions);
end

function testExactCountsRangesAndDeterminism(testCase)
d1 = design_stage2_development();
d2 = design_stage2_development();
verifyEqual(testCase, d1, d2);
verifyEqual(testCase, height(d1), 950);
verifyEqual(testCase, d1.Properties.VariableNames, ...
    {'id','split','config_id','event_id','p_scale','q_scale','zgrid_scale', ...
     'soc0','cdc_scale','r_sag','t_sag','T_sag','r_int','t_int','T_int'});
expected = struct('id_train',400,'id_val',100, ...
    'calib_id',50,'calib_grid',50,'calib_load',50, ...
    'calib_storage',50,'calib_compound',50, ...
    'dev_id',40,'dev_grid',40,'dev_load',40, ...
    'dev_storage',40,'dev_compound',40);
names = fieldnames(expected);
for i = 1:numel(names)
    verifyEqual(testCase, sum(d1.split == names{i}), expected.(names{i}));
end
verifyEqual(testCase, numel(unique(d1.id)), 950);
verifyEqual(testCase, numel(unique(d1.config_id)), 575);
verifyEqual(testCase, height(unique(d1(:,5:9),'rows')), 575);
verifyEqual(testCase, numel(unique(d1.event_id)), 950);
verifyEqual(testCase, height(unique(d1(:,10:15),'rows')), 950);
verifyEqual(testCase, numel(unique(d1.config_id(d1.split=="id_train"))),100);
verifyEqual(testCase, numel(unique(d1.config_id(d1.split=="id_val"))),25);
verifyEqual(testCase, accumarray(d1.config_id(d1.split=="id_train"),1), ...
    repmat(4,100,1));
for split = ["calib_id","calib_grid","calib_load","calib_storage", ...
        "calib_compound"]
    verifyEqual(testCase,numel(unique(d1.config_id(d1.split==split))),50);
end
for split = ["dev_id","dev_grid","dev_load","dev_storage","dev_compound"]
    verifyEqual(testCase,numel(unique(d1.config_id(d1.split==split))),40);
end

% Configurations and event IDs are globally owned by exactly one split.
for id = unique(d1.config_id)'
    verifyEqual(testCase, numel(unique(d1.split(d1.config_id==id))), 1);
    verifyEqual(testCase, height(unique(d1(d1.config_id==id,5:9),'rows')), 1);
end
compound=d1(endsWith(d1.split,"compound"),:);
verifyNotEqual(testCase,compound.p_scale,compound.q_scale);
verifyLessThan(testCase,abs(corr(compound.p_scale,compound.q_scale)),.95);
verifyLessThan(testCase,abs(corr(compound.p_scale,compound.zgrid_scale)),.95);
verifyEqual(testCase,height(unique(compound(:,5:9),'rows')),height(compound));
for id = unique(d1.event_id)'
    verifyEqual(testCase, numel(unique(d1.split(d1.event_id==id))), 1);
end

for split = unique(d1.split)'
    rows = d1(d1.split == split, :);
    if startsWith(split, "id_") || split == "calib_id" || split == "dev_id"
        verifyId(testCase, rows);
    elseif endsWith(split, "grid")
        verifyTrue(testCase, all(inOuter(rows.zgrid_scale, [.55,.70], [1.5,1.8])));
        verifyIdOther(testCase, rows, "grid");
    elseif endsWith(split, "load")
        verifyTrue(testCase, all(inOuter(rows.p_scale, [.65,.78], [1.22,1.35])));
        verifyTrue(testCase, all(inOuter(rows.q_scale, [.65,.78], [1.22,1.35])));
        verifyIdOther(testCase, rows, "load");
    elseif endsWith(split, "storage")
        verifyTrue(testCase, all(inOuter(rows.soc0, [55,65], [92,95])));
        verifyTrue(testCase, all(inOuter(rows.cdc_scale, [.88,.92], [1.08,1.12])));
        verifyIdOther(testCase, rows, "storage");
    else
        verifyTrue(testCase, all(inOuter(rows.zgrid_scale, [.55,.70], [1.5,1.8])));
        verifyTrue(testCase, all(inOuter(rows.p_scale, [.65,.78], [1.22,1.35])));
        verifyTrue(testCase, all(inOuter(rows.q_scale, [.65,.78], [1.22,1.35])));
        verifyTrue(testCase, all(inOuter(rows.soc0, [55,65], [92,95])));
        verifyTrue(testCase, all(inOuter(rows.cdc_scale, [.88,.92], [1.08,1.12])));
    end
end
verifyTrue(testCase, all(d1.t_sag >= .025));
verifyTrue(testCase, all(d1.T_sag >= .025));
verifyTrue(testCase, all(d1.T_int >= .02));
verifyTrue(testCase, all(d1.t_sag + d1.T_sag + .01 <= d1.t_int));
verifyTrue(testCase, all(d1.t_int + d1.T_int <= .19));
end

function verifyId(testCase, r)
verifyTrue(testCase, all(r.p_scale >= .85 & r.p_scale <= 1.15));
verifyTrue(testCase, all(r.q_scale >= .85 & r.q_scale <= 1.15));
verifyTrue(testCase, all(r.zgrid_scale >= .8 & r.zgrid_scale <= 1.2));
verifyTrue(testCase, all(r.soc0 >= 70 & r.soc0 <= 90));
verifyTrue(testCase, all(r.cdc_scale >= .95 & r.cdc_scale <= 1.05));
end

function verifyIdOther(testCase, r, exceptional)
if exceptional ~= "load"
    verifyTrue(testCase, all(r.p_scale >= .85 & r.p_scale <= 1.15));
    verifyTrue(testCase, all(r.q_scale >= .85 & r.q_scale <= 1.15));
end
if exceptional ~= "grid"
    verifyTrue(testCase, all(r.zgrid_scale >= .8 & r.zgrid_scale <= 1.2));
end
if exceptional ~= "storage"
    verifyTrue(testCase, all(r.soc0 >= 70 & r.soc0 <= 90));
    verifyTrue(testCase, all(r.cdc_scale >= .95 & r.cdc_scale <= 1.05));
end
end

function tf = inOuter(x, low, high)
tf = (x >= low(1) & x <= low(2)) | (x >= high(1) & x <= high(2));
end
