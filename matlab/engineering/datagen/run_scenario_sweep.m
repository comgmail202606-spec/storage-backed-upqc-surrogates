function run_scenario_sweep(scenarioCsv, outDir, options)
%RUN_SCENARIO_SWEEP Batch-generate disturbance-scenario data for the PINN.
%   run_scenario_sweep(scenarioCsv, outDir) reads a scenario table (columns
%   id, split, r_sag, t_sag, T_sag, r_int, t_int, T_int), applies each
%   scenario to the disturbance Step blocks of mv_storage_upqc_submission,
%   simulates an optional warm-up followed by the 0.2 s study window, and
%   saves one -v7 .mat per scenario plus an append-only index.csv
%   (crash-safe, resumable: finished ids are skipped).
%
%   Name-value arguments:
%       WarmupS          steady-state warm-up before the recorded window
%       RecordDurationS  recorded study-window duration (default 0.2 s)
%
%   Events are shifted by WarmupS in Simulink, while theta and saved time
%   remain relative to the recorded window.  Filtering is applied at full
%   rate before cropping, preventing the old t=0 endpoint-filter artefact.

arguments
    scenarioCsv (1,1) string
    outDir      (1,1) string = "data"
    options.WarmupS (1,1) double {mustBeNonnegative} = 0
    options.RecordDurationS (1,1) double {mustBePositive} = 0.2
    options.ModelName (1,1) string = "mv_storage_upqc_submission"
    options.ShardIndex (1,1) double {mustBeInteger,mustBePositive} = 1
    options.ShardCount (1,1) double {mustBeInteger,mustBePositive} = 1
end

warmupS = options.WarmupS;
recordDurationS = options.RecordDurationS;

modelDir = fileparts(fileparts(mfilename('fullpath')));
cd(modelDir);
modelName = char(options.ModelName);
modelPath = fullfile(modelDir, [modelName '.slx']);
modelSha256 = sha256File(modelPath);
scenarioCsvSha256 = sha256File(scenarioCsv);
modelWasLoaded = bdIsLoaded(modelName);
load_system(modelName);
modelGuard = onCleanup(@() closeOwnedModel(modelName, modelWasLoaded)); %#ok<NASGU>

dist = [modelName '/10 kV Grid and Disturbance/' ...
        'Grid Disturbance Signal Generator'];
blkSagStart = [dist '/Sag Start'];
blkSagEnd   = [dist '/Sag End'];
blkIntStart = [dist '/Interruption Start'];
blkIntEnd   = [dist '/Interruption End'];

if ~isfolder(outDir), mkdir(outDir); end
assert(options.ShardIndex <= options.ShardCount, ...
    'ShardIndex must not exceed ShardCount');
if options.ShardCount == 1
    indexCsv = fullfile(outDir, 'index.csv');
else
    indexCsv = fullfile(outDir, sprintf('index_shard_%02d_of_%02d.csv', ...
        options.ShardIndex, options.ShardCount));
end

scenarios = readtable(scenarioCsv);
rowIndex = (1:height(scenarios))';
scenarios = scenarios(mod(rowIndex - 1, options.ShardCount) == ...
    options.ShardIndex - 1, :);
doneIds = doneScenarioIds(indexCsv);

fprintf('parsim license available: %d\n', ...
    license('test', 'Distrib_Computing_Toolbox'));
fprintf('logical cores: %d\n', feature('numcores'));
fprintf('scenarios total: %d, already done: %d\n', ...
    height(scenarios), numel(doneIds));
fprintf('shard: %d/%d\n', options.ShardIndex, options.ShardCount);

% NOTE: no FastRestart -- it crashes this model in -batch mode (access
% violation at first sim). At ~43 s per scenario, plain sequential sims
% are fast enough and robust.

maWindow = 101;      % 0.5 ms at 5 us -> kills 10 kHz PWM ripple
stride = 10;         % 5 us -> 50 us
solverStepS = 5e-6;
sampleStepS = solverStepS * stride;
expectedPoints = round(recordDurationS / sampleStepS) + 1;
phaseBase = 10e3 / sqrt(3);

for k = 1:height(scenarios)
    sc = scenarios(k, :);
    if ismember(sc.id, doneIds)
        continue
    end
    ticSim = tic;
    status = "ok"; message = ""; nPoints = 0;
    try
        depth = 1 - sc.r_sag;
        simIn = Simulink.SimulationInput(modelName);
        % Apply per-scenario parameters to SimulationInput rather than the
        % loaded source model.  This keeps the .slx clean and makes repeated
        % sweeps independent of call order.
        simIn = simIn.setBlockParameter(blkSagStart, ...
            'Time', num2str(warmupS + sc.t_sag, '%.17g'));
        simIn = simIn.setBlockParameter(blkSagStart, ...
            'After', num2str(-depth, '%.17g'));
        simIn = simIn.setBlockParameter(blkSagEnd, ...
            'Time', num2str(warmupS + sc.t_sag + sc.T_sag, '%.17g'));
        simIn = simIn.setBlockParameter(blkSagEnd, ...
            'After', num2str(depth, '%.17g'));
        simIn = simIn.setBlockParameter(blkIntStart, ...
            'Time', num2str(warmupS + sc.t_int, '%.17g'));
        simIn = simIn.setBlockParameter(blkIntStart, 'After', '-1');
        simIn = simIn.setBlockParameter(blkIntEnd, ...
            'Time', num2str(warmupS + sc.t_int + sc.T_int, '%.17g'));
        simIn = simIn.setBlockParameter(blkIntEnd, 'After', '1');
        simIn = simIn.setModelParameter('StopTime', ...
            num2str(warmupS + recordDurationS, '%.17g'));
        out = sim(simIn);

        tFull = out.upqc_load_vabc.time;
        vabc = out.upqc_load_vabc.signals.values;
        vpu = sqrt(sum(vabc .^ 2, 2) / 3) / phaseBase;
        vdc = out.upqc_dc_voltage.signals.values;
        soc = out.upqc_battery_soc.signals.values;
        vsrc = out.upqc_grid_source_voltage_pu.signals.values;
        sagFlag = double(out.upqc_disturbance_flag.signals.values);
        intFlag = double(out.upqc_interruption_flag.signals.values);

        % Filter the full simulation first.  With WarmupS>0 the recorded
        % t=0 sample is an interior point, not a shrunken filter endpoint.
        vpuFiltered = movmean(vpu, maWindow, 'Endpoints', 'shrink');
        vdcFiltered = movmean(vdc, maWindow, 'Endpoints', 'shrink');
        vsrcFiltered = movmean(vsrc, maWindow, 'Endpoints', 'shrink');
        [cropError, cropStart] = min(abs(tFull - warmupS));
        assert(cropError <= solverStepS / 2 + eps, ...
            'warm-up boundary is not on the fixed-step time grid');
        idx = cropStart:stride:cropStart + stride * (expectedPoints - 1);
        assert(idx(end) <= numel(tFull), ...
            'simulation output does not cover the requested record window');

        t = (0:expectedPoints-1)' * sampleStepS;
        v_pu = vpuFiltered(idx);
        v_dc = vdcFiltered(idx);
        soc = soc(idx);
        v_src_pu = vsrcFiltered(idx);
        sag_flag = sagFlag(idx);
        int_flag = intFlag(idx);
        theta = [sc.r_sag, sc.t_sag, sc.T_sag, sc.r_int, sc.t_int, sc.T_int];
        meta = struct('id', sc.id, 'split', char(sc.split), ...
            'sample_step_s', sampleStepS, ...
            'solver_step_s', solverStepS, ...
            'ma_window_s', maWindow * solverStepS, ...
            'filter_position', 'full-rate-before-crop', ...
            'warmup_s', warmupS, ...
            'record_duration_s', recordDurationS, ...
            'raw_crop_time_s', tFull(cropStart), ...
            'raw_crop_start_index', cropStart, ...
            'raw_crop_end_index', idx(end), ...
            'model_sha256', modelSha256, ...
            'scenario_csv_sha256', scenarioCsvSha256, ...
            'generated_utc', char(datetime('now', 'TimeZone', 'UTC', ...
                'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX')), ...
            'model', modelName);
        nPoints = numel(t);

        assert(nPoints == expectedPoints, ...
            'recorded window has an unexpected number of samples');
        assert(abs(t(1)) < 1e-12 && ...
               abs(t(end) - recordDurationS) < sampleStepS / 10, ...
            'recorded time endpoints are incorrect');
        assert(all(diff(t) > 0), 'recorded time must be strictly increasing');
        assert(all(isfinite([v_pu(:); v_dc(:); soc(:)])), ...
            'recorded trajectories contain non-finite values');

        save(fullfile(outDir, sprintf('scenario_%04d.mat', sc.id)), ...
            't', 'v_pu', 'v_dc', 'soc', 'v_src_pu', 'sag_flag', ...
            'int_flag', 'theta', 'meta', '-v7');
    catch ME
        status = "fail"; message = string(ME.message);
    end
    simSeconds = toc(ticSim);
    appendIndex(indexCsv, sc, status, message, simSeconds, nPoints);
    fprintf('[%3d/%3d] id=%d %s  %.1f s  %s', k, height(scenarios), ...
        sc.id, char(sc.split), simSeconds, status);
    if status == "fail"
        fprintf('  %s', message);
    end
    fprintf('\n');
    clear t v_pu v_dc soc v_src_pu sag_flag int_flag theta meta simIn
end
fprintf('sweep finished.\n');
end

function closeOwnedModel(modelName, modelWasLoaded)
% Simulation callbacks mark this legacy model Dirty.  If this function
% loaded the model, close it without saving so those runtime-only changes
% never leak into the source .slx or a later sweep.
if ~modelWasLoaded && bdIsLoaded(modelName)
    close_system(modelName, 0);
end
end

function ids = doneScenarioIds(indexCsv)
if ~isfile(indexCsv)
    ids = []; return
end
T = readtable(indexCsv);
ids = T.id(string(T.status) == "ok");
end

function appendIndex(indexCsv, sc, status, message, simSeconds, nPoints)
isNew = ~isfile(indexCsv);
fid = fopen(indexCsv, 'a');
assert(fid > 0, 'cannot open index.csv');
if isNew
    fprintf(fid, 'id,split,r_sag,t_sag,T_sag,r_int,t_int,T_int,status,');
    fprintf(fid, 'sim_seconds,n_points,message\n');
end
fprintf(fid, '%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%.2f,%d,"%s"\n', ...
    sc.id, char(sc.split), sc.r_sag, sc.t_sag, sc.T_sag, sc.r_int, ...
    sc.t_int, sc.T_int, char(status), simSeconds, nPoints, ...
    char(strrep(message, '"', '''')));
fclose(fid);
end

function digest = sha256File(path)
% Binary-safe SHA-256 used in every generated scenario's provenance.
md = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(path, 'rb');
assert(fid > 0, 'cannot hash file: %s', path);
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
while ~feof(fid)
    bytes = fread(fid, 1024 * 1024, '*uint8');
    if ~isempty(bytes)
        md.update(typecast(bytes, 'int8'));
    end
end
bytes = typecast(md.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2).', 1, []));
end
