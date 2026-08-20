function make_submission_resonance_grid(options)
%MAKE_SUBMISSION_RESONANCE_GRID Generate controlled warm-start simulations.
arguments
    options.WarmupS (1,1) double {mustBePositive} = 2.0
    options.ModelName (1,1) string = "mv_storage_upqc_submission"
    options.ShardIndex (1,1) double {mustBeInteger,mustBePositive} = 1
    options.ShardCount (1,1) double {mustBeInteger,mustBePositive} = 1
end
root = fileparts(mfilename('fullpath'));
outDir = fullfile(root, 'data_submission', 'resonance_grid');
if ~isfolder(outDir), mkdir(outDir); end
csvPath = fullfile(outDir, 'scenarios.csv');
design = generate_resonance_grid();
if isfile(csvPath)
    existing = readtable(csvPath, 'VariableNamingRule', 'preserve');
    assertDesignEquivalent(design, existing);
else
    writetable(design, csvPath);
end
run_scenario_sweep(string(csvPath), string(outDir), ...
    WarmupS=options.WarmupS, RecordDurationS=0.2, ...
    ModelName=options.ModelName, ShardIndex=options.ShardIndex, ...
    ShardCount=options.ShardCount);
end

function assertDesignEquivalent(expected, actual)
assert(isequal(expected.Properties.VariableNames, ...
               actual.Properties.VariableNames) && ...
       height(expected) == height(actual), ...
    'frozen resonance grid schema has changed');
for k = 1:width(expected)
    lhs = expected{:, k}; rhs = actual{:, k};
    if isnumeric(lhs)
        tol = 1e-12 * max(1, max(abs(lhs), [], 'all'));
        assert(all(abs(lhs - rhs) <= tol, 'all'), ...
            'frozen resonance grid has changed');
    else
        assert(isequal(string(lhs), string(rhs)), ...
            'frozen resonance grid has changed');
    end
end
end
