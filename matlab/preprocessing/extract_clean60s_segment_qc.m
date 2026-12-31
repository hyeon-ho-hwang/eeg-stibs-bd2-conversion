% extract_clean60s_segment_qc.m
% Quality-controlled selection of a single 60-s continuous resting-state EEG
% segment per recording using two-stage prescreening and multi-metric QC.
% Quality criteria govern segment selection only and do not alter exported signals.
% Dependencies: EEGLAB and Signal Processing Toolbox.

function selection_results = extract_clean60s_segment_qc(useParallel)
if nargin<1, useParallel = false; end
validateattributes(useParallel,{'logical'},{'scalar'});
fprintf('========== Clean 60 s Segment Selection ==========\n');
fprintf('Start time: %s\n\n', char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
old = rng(42,'twister');
restore = onCleanup(@() rng(old));

paths = struct();
paths.preprocessed       = fullfile('data', 'preprocessed');
paths.save_selected  = fullfile('data', 'clean60s_set');
if ~isfolder(paths.save_selected)
    mkdir(paths.save_selected);
elseif ~isempty(setdiff({dir(paths.save_selected).name},{'.','..'}))
    error('STIBS:ExistingSelection','Use an empty selection directory to avoid mixing recordings from different runs.');
end

params = struct();

params.segment_length_sec = 60;

params.amplitude_threshold = 90;

params.fast_segment_topK   = 10;

params.quality = struct();
params.quality.kurtosis_max_dev      = 5;
params.quality.spectral_slope_range  = [-2.5, -0.5];
params.quality.spectral_pass_ratio   = 0.80;
params.quality.variance_within_ratio = 0.80;
params.quality.gradient_zthr         = 6;

params.quality.weights = struct( ...
    'amplitude', 0.30, ...
    'variance',  0.20, ...
    'kurtosis',  0.20, ...
    'spectral',  0.15, ...
    'gradient',  0.15);

params.quality.prescreen_amp_quantile    = 99.9;
params.quality.prescreen_amp_pass_ratio  = 0.90;
params.quality.fullqc_amp_win_sec        = 0.20;
params.quality.fullqc_amp_pass_ratio     = 0.90;
params.quality.kurtosis_pass_ratio       = 0.90;

params.quality.exclude_alpha             = true;
params.quality.alpha_mask_range          = [8 12];
params.quality.spectral_auto_calibrate   = true;
params.quality.spectral_auto_win_sec     = 10;
params.quality.spectral_auto_num_windows = 12;
params.quality.spectral_auto_half_range  = 0.9;
params.quality.spectral_auto_clamp       = [-4.0, -0.2];

params.quality.gradient_use_bandlimit = true;
params.quality.gradient_band_hz       = [1 45];
params.quality.gradient_filter_order  = 4;
params.quality.gradient_quantile      = 99.9;
params.quality.gradient_pass_ratio    = 0.80;

params.qc_log = struct( ...
    'enable', true, ...
    'print_prescreen', true, ...
    'print_fullqc', true, ...
    'max_examples', 5 ...
);

params.io = struct();
params.io.savemode         = 'twofiles';
params.io.filename_suffix  = '_clean60s';
params.io.setname_suffix   = '_clean60s';
params.io.clear_icaact     = true;

file_struct = dir(fullfile(paths.preprocessed, '*.set'));
if isempty(file_struct)
    error('No .set files found in: %s', paths.preprocessed);
end
file_list = {file_struct.name};
n_files   = numel(file_list);
fprintf('Found %d file(s) to process.\n\n', n_files);

selection_results = cell(n_files,1);
overall_tic = tic;
if useParallel
    if isempty(gcp('nocreate')), parpool('local'); end
    parfor i = 1:n_files
        selection_results{i} = selectAndSaveBest60sSET(file_list{i},paths,params);
    end
else
    for i = 1:n_files
        selection_results{i} = selectAndSaveBest60sSET(file_list{i},paths,params);
    end
end
generateSelectionSummarySET(selection_results,n_files,overall_tic,paths.save_selected,params);
if any(cellfun(@(v) strcmp(v.status,'failed'),selection_results))
    error('At least one recording failed. Inspect the private selection summary.');
end
end

function result = selectAndSaveBest60sSET(file_name, paths, params)
    t0 = tic;
    result = struct('file', file_name, 'status', '', 'message', '', ...
                    'segment_info', [], 'processing_time', 0);
    try
        EEG = pop_loadset('filename', file_name, 'filepath', paths.preprocessed);
        validateEEGData(EEG);

        if any(~isfinite(EEG.data(:)))
            if isfield(params,'qc_log') && params.qc_log.enable
                logQC('[QC][%s] SUBJECT SKIPPED: NaN/Inf detected in preprocessed EEG.', file_name);
            end
            result.status = 'no_clean_segment';
            result.message = 'Subject skipped due to NaN/Inf in preprocessed EEG.';
            result.processing_time = toc(t0);
            return;
        end

        params_local = params;
        if isfield(params_local,'quality') && isfield(params_local.quality,'spectral_auto_calibrate') ...
                && params_local.quality.spectral_auto_calibrate
            try
                [slope_range, calinfo] = calibrateSpectralSlopeRange(EEG, params_local);
                params_local.quality.spectral_slope_range = slope_range;
                params_local.quality.spectral_calibration = calinfo;
                if isfield(params_local,'qc_log') && params_local.qc_log.enable
                    logQC('[QC][%s] Spectral slope auto-calibrated: range=[%.2f, %.2f], median=%.2f, MAD=%.2f, n=%d', ...
                          file_name, slope_range(1), slope_range(2), calinfo.median, calinfo.mad, calinfo.n);
                end
            catch MEc
                warning('Spectral slope auto-calibration failed; using default range [%g,%g]. Reason: %s', ...
                    params_local.quality.spectral_slope_range(1), params_local.quality.spectral_slope_range(2), MEc.message);
            end
        end

        [~, seg_info] = findBestQualitySegment(EEG, params_local, file_name);
        if isempty(seg_info)
            result.status = 'no_clean_segment';
            result.message = 'No segment passed the full quality assessment.';
            result.processing_time = toc(t0);
            return;
        end

        out_fullpath = saveSelectedSegmentAsSET(paths.save_selected, file_name, ...
                             EEG, seg_info, params_local);
        logQC('%s: saved selected .set -> %s', file_name, out_fullpath);

        result.status = 'successful';
        result.segment_info = seg_info;
        result.processing_time = toc(t0);

    catch ME
        result.status = 'failed';
        result.message = sprintf('ERROR: %s (File: %s, Line: %d)', ...
            ME.message, ME.stack(1).name, ME.stack(1).line);
        result.processing_time = toc(t0);
    end
end

function logQC(msg,varargin)
    fprintf([msg '\n'],varargin{:});
end

function [clean_segment, segment_info] = findBestQualitySegment(EEG, params, file_name)
    verbose = isfield(params,'qc_log') && params.qc_log.enable;
    doPres  = verbose && params.qc_log.print_prescreen;
    doFull  = verbose && params.qc_log.print_fullqc;
    maxex   = 5;
    if isfield(params,'qc_log') && isfield(params.qc_log,'max_examples')
        maxex = params.qc_log.max_examples;
    end

    data  = double(EEG.data);
    srate = EEG.srate;
    segSamp = params.segment_length_sec * srate;
    clean_segment = [];
    segment_info  = [];

    if size(data,2) < segSamp
        if verbose
            logQC('[QC][%s] Data shorter than required segment (%ds).', file_name, params.segment_length_sec);
        end
        return;
    end

    step = srate;
    starts = 1:step:(size(data,2) - segSamp + 1);
    if isfield(EEG,'event') && ~isempty(EEG.event)
        for ev = reshape(EEG.event,1,[])
            code = string(ev.type);
            if strcmpi(code,"boundary") || code=="-99"
                lat = str2double(string(ev.latency));
                assert(isscalar(lat) && isfinite(lat),'Invalid boundary latency.');
                starts = starts(~(starts<=lat & lat<=starts+segSamp-1));
            end
        end
    end
    nCand = numel(starts);
    if nCand == 0
        if verbose
            logQC('[QC][%s] No candidate windows for %ds.', file_name, params.segment_length_sec);
        end
        return;
    end
    pre_scores = -inf(nCand,1);
    preInfos(nCand) = struct('amp_fail',false,'amp_peak',NaN, ...
                             'amp_pass_ratio',NaN,'amp_q_max',NaN, ...
                             'grad_pass_ratio_fast',NaN,'kurt_pass_ratio_fast',NaN, ...
                             'start_sec',NaN);

    for i = 1:nCand
        ix = starts(i):(starts(i)+segSamp-1);
        seg = data(:, ix);
        [pre_scores(i), preInfo] = quickPrescreenScore(seg, params, srate);
        preInfos(i).amp_fail             = preInfo.amp_fail;
        preInfos(i).amp_peak             = preInfo.amp_peak;
        preInfos(i).amp_pass_ratio       = preInfo.amp_pass_ratio;
        preInfos(i).amp_q_max            = preInfo.amp_q_max;
        preInfos(i).grad_pass_ratio_fast = preInfo.grad_pass_ratio_fast;
        preInfos(i).kurt_pass_ratio_fast = preInfo.kurt_pass_ratio_fast;
        preInfos(i).start_sec            = (ix(1)-1)/srate;
    end

    amp_gate_cnt = sum([preInfos.amp_fail]);
    if doPres
        if amp_gate_cnt > 0
            logQC('[QC][%s] Prescreen amplitude gate: %d/%d discarded (thr=%g uV, q=%.1f%%, ch_pass>=%.2f).', ...
                  file_name, amp_gate_cnt, nCand, params.amplitude_threshold, ...
                  params.quality.prescreen_amp_quantile, params.quality.prescreen_amp_pass_ratio);
            exIdx = find([preInfos.amp_fail], min(maxex, amp_gate_cnt), 'first');
            for e = exIdx
                logQC('  - DISCARD @%.1fs: ch_pass=%.2f (<%.2f), max_q=%.1f uV', ...
                      preInfos(e).start_sec, preInfos(e).amp_pass_ratio, ...
                      params.quality.prescreen_amp_pass_ratio, preInfos(e).amp_q_max);
            end
        else
            logQC('[QC][%s] Prescreen amplitude gate: 0/%d discarded (thr=%g uV, q=%.1f%%, ch_pass>=%.2f).', ...
                  file_name, nCand, params.amplitude_threshold, ...
                  params.quality.prescreen_amp_quantile, params.quality.prescreen_amp_pass_ratio);
        end
    end

    validIdx = find(isfinite(pre_scores));
    if isempty(validIdx)
        if verbose
            logQC('[QC][%s] All %d candidates failed prescreen amplitude gate.', file_name, nCand);
        end
        return;
    end
    K = min(params.fast_segment_topK, numel(validIdx));
    [~, ord] = maxk(pre_scores(validIdx), K);
    idxTop = validIdx(ord);

    best_score = -inf; best_idx = NaN; best_q_info = [];
    failCount = struct('amplitude',0,'variance',0,'kurtosis',0,'spectral',0,'gradient',0);
    printed = 0;

    for j = 1:numel(idxTop)
        i = idxTop(j);
        ix = starts(i):(starts(i)+segSamp-1);
        seg = data(:, ix);
        q = assessSegmentQuality(seg, params, srate);
        seg_start = (ix(1)-1)/srate; seg_end = (ix(end)-1)/srate;

        if q.is_clean
            if verbose && doFull
                logQC(['[QC][%s] PASS Top-%d @%.1f–%.1fs | score=%.3f | ' ...
                                'amp_pass=%.2f | var_within=%.2f | kurt_pass=%.2f | spec_pass=%.2f | grad_pass=%.2f'], ...
                      file_name, j, seg_start, seg_end, q.composite_score, ...
                      q.amplitude_pass_ratio, q.variance_within, q.kurtosis_pass_ratio, ...
                      q.spectral_pass_ratio, q.gradient_pass_ratio);
            end
            if q.composite_score > best_score
                best_score = q.composite_score;
                best_idx   = i;
                best_q_info = q;
            end
        else
            if verbose && doFull && printed < maxex
                reasons = {};
                if ~q.amplitude_ok
                    reasons{end+1} = sprintf('Amplitude ch_pass=%.2f < %.2f (PTP window=%.0f ms, threshold=%g uV)', ...
                        q.amplitude_pass_ratio, params.quality.fullqc_amp_pass_ratio, ...
                        1000*params.quality.fullqc_amp_win_sec, params.amplitude_threshold);
                end
                if ~q.variance_ok
                    reasons{end+1} = sprintf('Variance within=%.2f < %.2f', ...
                        q.variance_within, params.quality.variance_within_ratio);
                end
                if ~q.kurtosis_ok
                    reasons{end+1} = sprintf('Kurtosis pass=%.2f < %.2f (max deviation=%.2f; threshold=%g)', ...
                        q.kurtosis_pass_ratio, params.quality.kurtosis_pass_ratio, ...
                        q.kurtosis_dev_max, params.quality.kurtosis_max_dev);
                end
                if ~q.spectral_ok
                    reasons{end+1} = sprintf('Spectral pass=%.2f < %.2f (score=%.2f; slope range [%g,%g])', ...
                        q.spectral_pass_ratio, params.quality.spectral_pass_ratio, q.spectral_score, ...
                        params.quality.spectral_slope_range(1), params.quality.spectral_slope_range(2));
                end
                if ~q.gradient_ok
                    reasons{end+1} = sprintf('Gradient pass=%.2f < %.2f (z-thr=%g; quantile=%.1f%%)', ...
                        q.gradient_pass_ratio, params.quality.gradient_pass_ratio, ...
                        params.quality.gradient_zthr, params.quality.gradient_quantile);
                end
                logQC('[QC][%s] FAIL Top-%d @%.1f–%.1fs | %s', ...
                      file_name, j, seg_start, seg_end, strjoin(reasons,'; '));
                printed = printed + 1;
            end
            failCount.amplitude = failCount.amplitude + ~q.amplitude_ok;
            failCount.variance  = failCount.variance  + ~q.variance_ok;
            failCount.kurtosis  = failCount.kurtosis  + ~q.kurtosis_ok;
            failCount.spectral  = failCount.spectral  + ~q.spectral_ok;
            failCount.gradient  = failCount.gradient  + ~q.gradient_ok;
        end
    end

    if isnan(best_idx)
        if verbose
            logQC('[QC][%s] No segment passed full QC (Top-%d evaluated).', file_name, numel(idxTop));
            logQC('  Fail counts: AMP=%d, VAR=%d, KURT=%d, SPEC=%d, GRAD=%d', ...
                  failCount.amplitude, failCount.variance, failCount.kurtosis, failCount.spectral, failCount.gradient);
        end
        clean_segment = []; segment_info  = []; return;
    end

    ix = starts(best_idx):(starts(best_idx)+segSamp-1);
    clean_segment = data(:, ix);
    segment_info = struct( ...
        'start_sample',   ix(1), ...
        'end_sample',     ix(end), ...
        'start_time_sec', (ix(1)-1)/srate, ...
        'end_time_sec',   (ix(end)-1)/srate, ...
        'num_candidates', sum(isfinite(pre_scores)), ...
        'quality_details', best_q_info);
end

function [s, pre] = quickPrescreenScore(seg, params, srate)
    amp_abs = abs(seg);
    q = params.quality.prescreen_amp_quantile;
    thr = params.amplitude_threshold;
    amp_q = prctile(amp_abs, q, 2);
    pass_ch = amp_q <= thr;
    pass_ratio = mean(pass_ch);

    pre = struct();
    pre.amp_peak = max(amp_abs, [], 'all');
    pre.amp_pass_ratio = pass_ratio;
    pre.amp_q_max = max(amp_q);

    if pass_ratio < params.quality.prescreen_amp_pass_ratio
        pre.amp_fail = true;
        pre.grad_pass_ratio_fast = NaN;
        pre.kurt_pass_ratio_fast = NaN;
        s = -Inf;  return;
    end
    pre.amp_fail = false;

    [~, grad_ratio_fast] = gradientQuality(seg, srate, params, true);
    pre.grad_pass_ratio_fast = grad_ratio_fast;

    kdev      = abs(kurtosis(seg, 1, 2) - 3);
    pre.kurt_pass_ratio_fast = mean(kdev < params.quality.kurtosis_max_dev);

    s = 0.5*pass_ratio + 0.3*pre.grad_pass_ratio_fast + 0.2*pre.kurt_pass_ratio_fast;
end

function quality = assessSegmentQuality(segment, params, srate)
    quality = struct();

    win = max(1, round(params.quality.fullqc_amp_win_sec * srate));
    ptp = movmax(segment, win, 2) - movmin(segment, win, 2);
    ptp_peak = max(ptp, [], 2);
    pass_ch_amp = ptp_peak < params.amplitude_threshold;
    amp_pass_ratio = mean(pass_ch_amp);
    quality.amplitude_pass_ratio = amp_pass_ratio;
    quality.amplitude_ok         = amp_pass_ratio >= params.quality.fullqc_amp_pass_ratio;
    quality.amplitude_score      = amp_pass_ratio;
    quality.amplitude_peak       = max(abs(segment(:)));
    quality.amplitude_ptp_peak   = max(ptp_peak);

    ch_var = var(segment, 0, 2);
    medv   = median(ch_var);
    madv   = median(abs(ch_var - medv)) / 0.6745;  madv = max(madv, eps);
    zv     = abs((ch_var - medv) / madv);
    within = mean(zv < 3);
    quality.variance_within  = within;
    quality.variance_ok      = within >= params.quality.variance_within_ratio;
    quality.variance_score   = within;

    kdev_ch = abs(kurtosis(segment, 1, 2) - 3);
    kpass_ratio = mean(kdev_ch < params.quality.kurtosis_max_dev);
    quality.kurtosis_pass_ratio = kpass_ratio;
    quality.kurtosis_dev_max    = max(kdev_ch);
    quality.kurtosis_ok         = kpass_ratio >= params.quality.kurtosis_pass_ratio;
    quality.kurtosis_score      = kpass_ratio;

    [spec_score, spec_pass]  = assessSpectralQuality(segment, srate, params);
    quality.spectral_score       = spec_score;
    quality.spectral_pass_ratio  = spec_pass;
    quality.spectral_ok          = (spec_pass >= params.quality.spectral_pass_ratio);

    [grad_ok, grad_ratio] = gradientQuality(segment, srate, params, false);
    quality.gradient_ok         = grad_ok;
    quality.gradient_pass_ratio = grad_ratio;
    quality.gradient_score      = grad_ratio;

    quality.is_clean = quality.amplitude_ok && quality.variance_ok && ...
                       quality.kurtosis_ok && quality.spectral_ok && quality.gradient_ok;

    if quality.is_clean
        w = params.quality.weights;
        quality.composite_score = w.amplitude * quality.amplitude_score + ...
                                  w.variance  * quality.variance_score  + ...
                                  w.kurtosis  * quality.kurtosis_score  + ...
                                  w.spectral  * quality.spectral_score  + ...
                                  w.gradient  * quality.gradient_score;
    else
        quality.composite_score = 0;
    end
end

function [spectral_score, pass_ratio] = assessSpectralQuality(segment, srate, params)
    nCh = size(segment, 1);
    scores = zeros(nCh, 1);
    slope_range = params.quality.spectral_slope_range;
    lo = slope_range(1); hi = slope_range(2); mid = mean(slope_range); half = (hi - lo)/2;

    has_robustfit = (exist('robustfit', 'file') == 2);

    for ic = 1:nCh
        try
            x = segment(ic, :);
            L = numel(x);

            win_len = min(L, max(4, round(2 * srate)));
            win     = hamming(win_len);
            nover   = floor(0.5 * win_len);

            nfft    = chooseNFFT(win_len, srate);

            [pxx, f] = pwelch(x, win, nover, nfft, srate);

            f_lo = 1;
            f_hi = min(45, srate/2 - 0.5);
            mask = (f >= f_lo) & (f <= f_hi);
            if nnz(mask) < 5
                scores(ic) = 0.2; continue;
            end

            lp = log10(max(pxx(mask), realmin('double')));
            lf = log10(f(mask));
            try
                lfq = linspace(lf(1), lf(end), 64);
                lpq = interp1(lf, lp, lfq, 'pchip');
            catch
                npt = min(32, numel(lf));
                lfq = linspace(lf(1), lf(end), npt);
                lpq = interp1(lf, lp, lfq, 'linear', 'extrap');
            end

            do_exclude = isfield(params, 'quality') && isfield(params.quality, 'exclude_alpha') && params.quality.exclude_alpha;
            if do_exclude
                if isfield(params.quality, 'alpha_mask_range') && numel(params.quality.alpha_mask_range) == 2
                    alpha_lo = params.quality.alpha_mask_range(1);
                    alpha_hi = params.quality.alpha_mask_range(2);
                else
                    alpha_lo = 8; alpha_hi = 12;
                end
                fgrid = 10.^lfq;
                keep  = ~(fgrid >= alpha_lo & fgrid <= alpha_hi);
                if nnz(keep) >= 5
                    lfq = lfq(keep);
                    lpq = lpq(keep);
                end
            end

            slope = estimateRobustSlopeLogLog(lfq(:), lpq(:), has_robustfit);

            d = abs(slope - mid);
            scores(ic) = max(0, 1 - d / max(half, eps));
        catch
            scores(ic) = 0.2;
        end
    end

    pass_mask  = scores > 0.3;
    pass_ratio = mean(pass_mask);
    if pass_ratio >= params.quality.spectral_pass_ratio
        spectral_score = mean(scores(pass_mask));
    else
        spectral_score = 0;
    end
end

function slope = estimateRobustSlopeLogLog(lf, lp, has_robustfit)
    valid = isfinite(lf) & isfinite(lp);
    x = lf(valid); y = lp(valid);

    if numel(x) < 5
        slope = 0;  return;
    end

    medx = median(x);
    medy = median(y);
    madx = median(abs(x - medx)) / 0.6745; madx = max(madx, eps);
    mady = median(abs(y - medy)) / 0.6745; mady = max(mady, eps);
    xz = (x - medx) / madx;
    yz = (y - medy) / mady;

    function b1 = try_robustfit(x_in, y_in, wfun, tune)
        warnID = 'stats:statrobustfit:IterationLimit';
        state = warning('error',warnID);
        restore = onCleanup(@() warning(state));
        [b, ~] = robustfit(x_in, y_in, wfun, tune, 'on');
        b1 = b(2) * (mady / madx);
    end

    if has_robustfit
        try
            slope = try_robustfit(xz, yz, 'huber', 1.345);
            if isfinite(slope); return; end
        catch
        end
        try
            slope = try_robustfit(xz, yz, 'bisquare', 4.685);
            if isfinite(slope); return; end
        catch
        end
    end

    try
        slope = theilSenSlope(x, y);
        if isfinite(slope); return; end
    catch
    end

    try
        qlo = quantile(x, 0.20); qhi = quantile(x, 0.80);
        keep = (x >= qlo) & (x <= qhi);
        p = polyfit(x(keep), y(keep), 1);
        slope = p(1);
    catch
        slope = 0;
    end
end

function m = theilSenSlope(x, y)
    x = x(:); y = y(:);
    n = numel(x);
    if n < 3
        m = 0; return;
    end
    S = []; S( (n*(n-1))/2 ) = 0;
    idx = 0;
    for i = 1:n-1
        dx = x(i+1:n) - x(i);
        dy = y(i+1:n) - y(i);
        valid = (dx ~= 0);
        ns = nnz(valid);
        if ns > 0
            S(idx+1:idx+ns) = dy(valid) ./ dx(valid);
            idx = idx + ns;
        end
    end
    if idx == 0
        m = 0;
    else
        m = median(S(1:idx));
    end
end

function [ok, score] = gradientQuality(segment, srate, params, fastMode)
    X = double(segment);

    if ~fastMode
        useBL = isfield(params.quality,'gradient_use_bandlimit') && params.quality.gradient_use_bandlimit;
        if useBL
            band = params.quality.gradient_band_hz;
            fo   = params.quality.gradient_filter_order;
            X = bandlimitForGradient(X, srate, band, fo);
        end
    end

    G = diff(X, 1, 2);
    medG = median(G, 2);
    gm = median(abs(G - medG), 2) / 0.6745;  gm = max(gm, eps);
    Gz = abs(G - medG) ./ gm;

    q = params.quality.gradient_quantile;
    zq = prctile(Gz, q, 2);

    zthr = params.quality.gradient_zthr;
    pass_ch = (zq < zthr);
    pass_ratio = mean(pass_ch);

    req = params.quality.gradient_pass_ratio;
    ok    = pass_ratio >= req;
    score = pass_ratio;
end

function Xf = bandlimitForGradient(X, srate, bandHz, eff_order)
    nyq = srate / 2;
    lo = max(0.1, min(bandHz(1), nyq*0.9));
    hi = min(bandHz(2), nyq*0.9);
    if lo >= hi
        Xf = X; return;
    end
    Wn = [lo hi] / nyq;
    filtOrder = max(1, round(eff_order / 4));
    [z, p, k] = butter(filtOrder, Wn, 'bandpass');
    [sos, g] = zp2sos(z, p, k);
    Xf = filtfilt(sos, g, X.').';
end

function [slope_range, calinfo] = calibrateSpectralSlopeRange(EEG, params)
    X = double(EEG.data);
    fs = EEG.srate;
    [nCh, nS] = size(X);

    win_sec = params.quality.spectral_auto_win_sec;
    nwin_target = params.quality.spectral_auto_num_windows;
    clamp = params.quality.spectral_auto_clamp;
    half_min = params.quality.spectral_auto_half_range;

    win_len = max(1, round(win_sec * fs));
    if nS < win_len
        slope_range = params.quality.spectral_slope_range;
        calinfo = struct('median', NaN, 'mad', NaN, 'n', 0, 'q10', NaN, 'q90', NaN, ...
                         'fallback', true, 'reason', 'recording shorter than calibration window');
        return;
    end

    starts = unique(round(linspace(1,nS-win_len+1,nwin_target)));
    nwin = numel(starts);

    has_robustfit = (exist('robustfit', 'file') == 2);
    slopes = nan(nCh, nwin);

    for iw = 1:nwin
        seg = X(:, starts(iw):(starts(iw)+win_len-1));
        for ic = 1:nCh
            x = seg(ic, :);
            [pxx, f] = localWelch(x, fs);
            f_lo = 1;
            f_hi = min(45, fs/2 - 0.5);
            mask = (f >= f_lo) & (f <= f_hi);
            if nnz(mask) < 5
                slopes(ic, iw) = NaN; continue;
            end
            lp = log10(max(pxx(mask), realmin('double')));
            lf = log10(f(mask));
            try
                lfq = linspace(lf(1), lf(end), 64);
                lpq = interp1(lf, lp, lfq, 'pchip');
            catch
                npt = min(32, numel(lf));
                lfq = linspace(lf(1), lf(end), npt);
                lpq = interp1(lf, lp, lfq, 'linear', 'extrap');
            end
            do_exclude = isfield(params, 'quality') && isfield(params.quality, 'exclude_alpha') && params.quality.exclude_alpha;
            if do_exclude
                if isfield(params.quality, 'alpha_mask_range') && numel(params.quality.alpha_mask_range) == 2
                    alpha_lo = params.quality.alpha_mask_range(1);
                    alpha_hi = params.quality.alpha_mask_range(2);
                else
                    alpha_lo = 8; alpha_hi = 12;
                end
                fgrid = 10.^lfq;
                keep  = ~(fgrid >= alpha_lo & fgrid <= alpha_hi);
                if nnz(keep) >= 5
                    lfq = lfq(keep);
                    lpq = lpq(keep);
                end
            end
            slopes(ic, iw) = estimateRobustSlopeLogLog(lfq(:), lpq(:), has_robustfit);
        end
    end

    v = slopes(:);
    v = v(isfinite(v));
    if numel(v) < 10
        slope_range = params.quality.spectral_slope_range;
        calinfo = struct('median', NaN, 'mad', NaN, 'n', numel(v), 'q10', NaN, 'q90', NaN, ...
                         'fallback', true, 'reason', 'insufficient slope samples');
        return;
    end

    med = median(v);
    mad_raw = median(abs(v - med));
    sigma_rob = 1.4826 * mad_raw;
    q10 = quantile(v, 0.10);
    q90 = quantile(v, 0.90);

    half = max(half_min, sigma_rob);
    mad = sigma_rob;
    lo = med - half;
    hi = med + half;

    lo = max(clamp(1), lo);
    hi = min(clamp(2), hi);
    if ~(lo < hi)
        lo = params.quality.spectral_slope_range(1);
        hi = params.quality.spectral_slope_range(2);
        calinfo = struct('median', med, 'mad', mad, 'n', numel(v), 'q10', q10, 'q90', q90, ...
                         'fallback', true, 'reason', 'collapsed range after clamping');
        slope_range = [lo, hi];
        return;
    end

    slope_range = [lo, hi];
    calinfo = struct('median', med, 'mad', mad, 'n', numel(v), 'q10', q10, 'q90', q90, ...
                     'fallback', false, 'reason', '');
end

function [pxx, f] = localWelch(x, fs)
    L = numel(x);
    win_len = min(L, max(4, round(2 * fs)));
    win     = hamming(win_len);
    nover   = floor(0.5 * win_len);
    nfft    = chooseNFFT(win_len, fs);
    [pxx, f] = pwelch(x, win, nover, nfft, fs);
end

function nfft = chooseNFFT(win_len, fs)
    nfft_from_win = 2^nextpow2(win_len);
    nfft_from_bin = 2^nextpow2(max(1, round(2*fs)));
    nfft = max(nfft_from_win, nfft_from_bin);
    nfft = min(nfft, 16384);
end

function validateEEGData(EEG)
    if ~isfield(EEG, 'data') || isempty(EEG.data)
        error('EEG.data is missing or empty.');
    end
    if ~isfield(EEG, 'srate') || ~isscalar(EEG.srate) || EEG.srate <= 0
        error('EEG.srate is missing or invalid.');
    end
    assert(ismatrix(EEG.data) && EEG.srate==250 && size(EEG.data,1)==62, ...
        'Expected a continuous 62-channel recording at 250 Hz.');
    if ~isfield(EEG, 'nbchan') || EEG.nbchan ~= size(EEG.data,1)
        error('EEG.nbchan is missing or inconsistent with EEG.data.');
    end
end

function out_fullpath = saveSelectedSegmentAsSET(out_dir, in_filename, EEG_in, seg_info, params)
    [~, base_name, ~] = fileparts(in_filename);
    out_name  = sprintf('%s%s.set', base_name, params.io.filename_suffix);

    assert(~isfile(fullfile(out_dir,out_name)) && ...
        ~isfile(fullfile(out_dir,[base_name params.io.filename_suffix '.fdt'])), ...
        'Archive prior selection output before rerunning.');
    start_pt = seg_info.start_sample;
    end_pt   = seg_info.end_sample;
    EEG_sel  = pop_select(EEG_in, 'point', [start_pt end_pt]);

    try
        EEG_sel.setname = sprintf('%s%s', EEG_in.setname, params.io.setname_suffix);
    catch
        EEG_sel.setname = sprintf('%s%s', base_name, params.io.setname_suffix);
    end

    if isfield(params,'io') && isfield(params.io,'clear_icaact') && params.io.clear_icaact
        if isfield(EEG_sel, 'icaact'); EEG_sel.icaact = []; end
    end

    selection_metadata = struct( ...
        'segment_length_sec', params.segment_length_sec, ...
        'segment_info', seg_info, ...
        'sampling_rate', EEG_sel.srate, ...
        'num_channels', EEG_sel.nbchan, ...
        'num_samples',  EEG_sel.pnts, ...
        'channel_labels', {tryGetChanLabels(EEG_sel)}, ...
        'parameters', params, ...
        'original_file', in_filename, ...
        'processing_date', char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
    if ~isfield(EEG_sel,'etc') || isempty(EEG_sel.etc); EEG_sel.etc = struct(); end
    EEG_sel.etc.selection_metadata = selection_metadata;

    EEG_sel = eeg_checkset(EEG_sel);

    switch lower(params.io.savemode)
        case 'onefile'
            pop_saveset(EEG_sel, 'filename', out_name, ...
                                  'filepath', out_dir, 'savemode', 'onefile', 'check', 'on');
        otherwise
            pop_saveset(EEG_sel, 'filename', out_name, ...
                                  'filepath', out_dir, 'savemode', 'twofiles', 'check', 'on');
    end

    out_fullpath = fullfile(out_dir, out_name);
end

function labels = tryGetChanLabels(EEG)
    labels = {};
    try
        if isfield(EEG, 'chanlocs') && ~isempty(EEG.chanlocs)
            labels = arrayfun(@(c) c.labels, EEG.chanlocs, 'UniformOutput', false);
        end
    catch
        labels = {};
    end
end

function generateSelectionSummarySET(results, n_total, overall_tic, save_path, params)
    total_time_sec = toc(overall_tic);

    summary = struct();
    summary.successful = {};
    summary.failed = {};
    summary.no_clean_segment = {};
    summary.error_details = {};
    summary.segment_info = {};

    for i = 1:numel(results)
        if isempty(results{i}), continue; end
        res = results{i};
        switch res.status
            case 'successful'
                summary.successful{end+1}    = res.file;
                summary.segment_info{end+1}  = res.segment_info;
            case 'failed'
                summary.failed{end+1}        = res.file;
                summary.error_details{end+1} = struct('file', res.file, 'message', res.message);
            case 'no_clean_segment'
                summary.no_clean_segment{end+1} = res.file;
        end
    end

    fprintf('\n========== Selection Summary (.SET) ==========\n');
    fprintf('Total time: %.2f min (avg %.2f s/file)\n', total_time_sec/60, total_time_sec/max(n_total,1));
    n_s = numel(summary.successful);
    fprintf('Successful: %d/%d (%.1f%%)\n', n_s, n_total, 100*n_s/max(n_total,1));
    fprintf('Failed    : %d\n', numel(summary.failed));
    fprintf('Skipped   : %d (no clean segment)\n', numel(summary.no_clean_segment));
    fprintf('Segment length (s): %d | Amplitude threshold (uV): %g | Save mode: %s\n', ...
            params.segment_length_sec, params.amplitude_threshold, params.io.savemode);

    summary_filename = fullfile(save_path, sprintf('selection_summary_%s.mat', char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))));
    if isempty(summary.failed) && ~isempty(summary.successful)
        summary.selectionIndex = stibs_selection_index(save_path,summary);
    end
    save(summary_filename, 'summary', 'params');
    fprintf('\nSummary saved to: %s\n', summary_filename);
end
