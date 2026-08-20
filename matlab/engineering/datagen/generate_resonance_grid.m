function scenarios = generate_resonance_grid()
%GENERATE_RESONANCE_GRID Pre-specified factorial ground-truth sweep.
%
% Only residual sag voltage and sag duration vary.  Event timing,
% interruption gap and interruption duration are fixed, removing the timing
% confounding present in the exploratory random design.  The dense
% r_sag=0.80:0.01:0.90 range directly tests whether a resonance-like energy
% feature survives corrected warm-start simulation.

residuals = (0.80:0.01:0.90)';
durations = [0.030; 0.050; 0.080];
[rGrid, dGrid] = ndgrid(residuals, durations);
n = numel(rGrid);
tSag = repmat(0.060, n, 1);
tInt = tSag + dGrid(:) + 0.020;
scenarios = table((3001:3000+n)', repmat("resonance_grid", n, 1), ...
    rGrid(:), tSag, dGrid(:), zeros(n, 1), tInt, repmat(0.030, n, 1), ...
    'VariableNames', {'id','split','r_sag','t_sag','T_sag', ...
                      'r_int','t_int','T_int'});
assert(all(scenarios.t_int + scenarios.T_int <= 0.190 + eps), ...
    'resonance-grid events must fit in the 0.2 s record');
end
