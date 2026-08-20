function test_submission_event_scenario
%TEST_SUBMISSION_EVENT_SCENARIO Verify variable-event analysis windows.

s = submission_event_scenario(0.065, 0.035, 0.42, 0.145, 0.025);
assert(abs(s.sag_end_s - 0.100) < 1e-12, ...
    'sag end time is incorrect');
assert(abs(s.interruption_end_s - 0.170) < 1e-12, ...
    'interruption end time is incorrect');
assert(abs(s.sag_step - 0.58) < 1e-12, ...
    'sag envelope step is incorrect');
assert(abs(s.sag_fft_start_s - 0.0725) < 1e-12, ...
    'sag FFT window is not centered');
assert(abs(s.interruption_fft_start_s - 0.1475) < 1e-12, ...
    'interruption FFT window is not centered');
assert(abs(s.normal_start_s - 0.040) < 1e-12 && ...
    abs(s.normal_end_s - 0.060) < 1e-12, ...
    'normal-operation window is not the 20 ms pre-event interval');

didReject = false;
try
    submission_event_scenario(0.08, 0.015, 0.45, 0.14, 0.03);
catch
    didReject = true;
end
assert(didReject, 'scenario must reject events shorter than one 50 Hz cycle');
fprintf('submission event-scenario test passed\n');
end
