function make_submission_dataset(options)
%MAKE_SUBMISSION_DATASET Regenerate the fixed 182-scenario design safely.
%
% The final scenario CSVs stored below data_submission define the frozen
% design.  Reproduction replays those CSVs with the accepted model, a 2.0 s
% electrical warm-up, and a relative 0.2 s record.

arguments
    options.Groups (1,:) string = ["base", "shallow"]
    options.WarmupS (1,1) double {mustBePositive} = 2.0
    options.ModelName (1,1) string = "mv_storage_upqc_submission"
    options.ShardIndex (1,1) double {mustBeInteger,mustBePositive} = 1
    options.ShardCount (1,1) double {mustBeInteger,mustBePositive} = 1
    options.PrepareOnly (1,1) logical = false
end

root = fileparts(mfilename('fullpath'));
submissionRoot = fullfile(root, 'data_submission');
if ~isfolder(submissionRoot), mkdir(submissionRoot); end

groups = options.Groups;
assert(all(ismember(groups, ["base", "shallow"])), ...
    'Groups may contain only "base" and "shallow"');

if ismember("base", groups)
    replayFixedDesign(fullfile(submissionRoot, 'train_base'), 150, ...
        options.WarmupS, options.ModelName, options.ShardIndex, ...
        options.ShardCount, options.PrepareOnly);
end
if ismember("shallow", groups)
    replayFixedDesign(fullfile(submissionRoot, 'train_shallow'), 32, ...
        options.WarmupS, options.ModelName, options.ShardIndex, ...
        options.ShardCount, options.PrepareOnly);
end
end

function replayFixedDesign(outDir, expectedCount, warmupS, modelName, ...
        shardIndex, shardCount, prepareOnly)
targetCsv = fullfile(outDir, 'scenarios.csv');
assert(isfile(targetCsv), 'frozen submission design not found: %s', targetCsv);
design = readtable(targetCsv, 'VariableNamingRule', 'preserve');
assert(height(design) == expectedCount, ...
    'frozen submission design has %d rows; expected %d', ...
    height(design), expectedCount);
if prepareOnly, return; end
run_scenario_sweep(string(targetCsv), string(outDir), ...
    WarmupS=warmupS, RecordDurationS=0.2, ModelName=modelName, ...
    ShardIndex=shardIndex, ShardCount=shardCount);
end
