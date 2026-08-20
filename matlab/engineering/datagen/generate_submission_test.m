function scenarios = generate_submission_test(seed)
%GENERATE_SUBMISSION_TEST Deterministic, stratified final-test design.
%
% The CSV may be generated and hashed before model locking, but its Simulink
% targets must not be produced until make_submission_test verifies the lock
% manifest.  Six five-scenario strata cover interpolation and five distinct
% generalisation regimes without reusing development-validation points.

arguments
    seed (1,1) double = 9031
end
stream = RandStream('mt19937ar', 'Seed', seed);
spec = { ...
    "interpolation",  [0.25 0.85], [0.061 0.088], [0.025 0.055]; ...
    "deep",           [0.11 0.18], [0.061 0.088], [0.025 0.055]; ...
    "long",           [0.25 0.85], [0.060 0.065], [0.070 0.095]; ...
    "shallow",        [0.91 0.98], [0.061 0.088], [0.025 0.055]; ...
    "threshold_near", [0.82 0.90], [0.061 0.080], [0.035 0.070]; ...
    "duration_corner",[0.20 0.95], [0.060 0.065], [0.085 0.095]};

root = fileparts(mfilename('fullpath'));
base = readtable(fullfile(root, 'data', 'scenarios.csv'), ...
    'VariableNamingRule', 'preserve');
shallow = readtable(fullfile(root, 'data_shallow', 'scenarios.csv'), ...
    'VariableNamingRule', 'preserve');
resonance = generate_resonance_grid();
knownTheta = [base{:, 3:8}; shallow{:, 3:8}; resonance{:, 3:8}];

rows = zeros(size(spec, 1) * 5, 6);
labels = strings(size(rows, 1), 1);
k = 0;
for s = 1:size(spec, 1)
    for j = 1:5
        rSag = uniform(stream, spec{s, 2});
        tSag = uniform(stream, spec{s, 3});
        durSag = uniform(stream, spec{s, 4});
        durIntMax = min(0.045, 0.190 - tSag - durSag - 0.010);
        assert(durIntMax >= 0.020 - eps, ...
            'test-stratum bounds leave no feasible interruption duration');
        durInt = uniform(stream, [0.020, max(0.020, durIntMax)]);
        gapMax = 0.190 - (tSag + durSag + durInt);
        assert(gapMax >= 0.010, 'test-stratum bounds produce overlapping events');
        gap = uniform(stream, [0.010, min(0.030, gapMax)]);
        k = k + 1;
        rows(k, :) = [rSag, tSag, durSag, 0, ...
                      tSag + durSag + gap, durInt];
        labels(k) = "final_" + spec{s, 1};
    end
end
scenarios = array2table(rows, 'VariableNames', ...
    {'r_sag','t_sag','T_sag','r_int','t_int','T_int'});
scenarios.split = labels;
scenarios.id = (4001:4000+height(scenarios))';
scenarios = movevars(scenarios, {'id','split'}, 'Before', 1);
assert(height(unique(scenarios(:, 3:end), 'rows')) == height(scenarios), ...
    'final-test design contains duplicate parameter rows');
for i = 1:height(scenarios)
    assert(~any(max(abs(knownTheta - scenarios{i, 3:8}), [], 2) < 1e-12), ...
        'final-test row duplicates training/development scenario parameters');
end
end

function value = uniform(stream, bounds)
value = bounds(1) + diff(bounds) * rand(stream);
end
