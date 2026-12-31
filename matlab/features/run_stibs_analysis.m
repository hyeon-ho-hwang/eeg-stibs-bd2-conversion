% run_stibs_analysis.m
% Spatiotemporal Information-Based Similarity (STIBS, STNRI, braSTNRI, braSTIBS)
% computation from 62-channel resting-state EEG using GFP/rGFP binary symbolization
% and 1000 shuffled surrogates per sequence. Adaptive stopping is optional.

function results = run_stibs_analysis(useParallel,adaptiveStopping,capNonoverlap)
% Set capNonoverlap to true for the stricter non-overlapping-window sensitivity check.
if nargin<1, useParallel = false; end
if nargin<2, adaptiveStopping = false; end
if nargin<3, capNonoverlap = false; end
validateattributes(capNonoverlap,{'logical'},{'scalar'});
validateattributes(adaptiveStopping,{'logical'},{'scalar'});
validateattributes(useParallel,{'logical'},{'scalar'});

inputDir     = fullfile('data', 'clean60s_set');

expectedNCh     = 62;
Fs_expected     = 250;

m_values        = 4:8;
numSurrogates   = 1000;
rngSeed         = 12345;

minExpectedCnt  = 10;

SeqMC.minIter        = 200;
SeqMC.checkEvery     = 50;
SeqMC.relChangeZ     = 0.01;
SeqMC.consecReq      = 2;
SeqMC.epsv           = 1e-12;
SeqMC.enable         = adaptiveStopping;

SeqMC.c_mu           = 0.20;
SeqMC.tauMu          = 1e-3;

SeqMC.Smin_global    = 300;
SeqMC.Smin_roi       = 500;

SeqMC.seDeltaThresh  = 0.005;

[regionNames, regionChannels] = define_rois_62ch_custom();
nRegions = numel(regionNames);

if useParallel && isempty(gcp('nocreate')), parpool('local'); end
outFileName = fullfile(inputDir, 'STIBS_STNRI_EffZ_2Donly_seqMC_clean.mat');
assert(~isfile(outFileName), 'Archive the previous analysis before running again.');

selectionIndex = stibs_selection_index(inputDir);
FileList = cellstr(selectionIndex.FileName);
nFiles   = numel(FileList);
fprintf('Found %d file(s).\n', nFiles);

results(nFiles) = struct('SubjectID',[],'Fs',[],'Analysis',[],'Meta',[]);

for subjIdx = 1:nFiles
    fname = FileList{subjIdx};
    fprintf('\n----- Subject %d/%d: %s -----\n', subjIdx, nFiles, fname);

    try
        EEG  = pop_loadset('filename', fname, 'filepath', inputDir);
        data = double(EEG.data);

        if ~ismatrix(data)
            error('EEG.data must be a 2-D matrix (channels × time). Found ndims=%d.', ndims(data));
        end
        [nCh, ~] = size(data);
        if nCh ~= expectedNCh
            error('Expected %d channels, got %d.', expectedNCh, nCh);
        end
        if any(~isfinite(data(:)))
            error('Data contains NaN or Inf.');
        end

        Fs = EEG.srate;
        assert(isscalar(Fs) && Fs==Fs_expected && size(data,2)==60*Fs, ...
            'Expected a continuous 60-s segment sampled at 250 Hz.');
        chanNames = { ...
         'FP1','FPZ','FP2','AF3','AF4','F7','F5','F3','F1','FZ','F2','F4','F6','F8', ...
         'FT7','FC5','FC3','FC1','FCZ','FC2','FC4','FC6','FT8','T7','C5','C3','C1','CZ','C2','C4','C6','T8', ...
         'TP7','CP5','CP3','CP1','CPZ','CP2','CP4','CP6','TP8','P7','P5','P3','P1','PZ','P2','P4','P6','P8', ...
         'PO7','PO5','PO3','POZ','PO4','PO6','PO8','CB1','O1','OZ','O2','CB2'};

        labels = upper(strtrim(string({EEG.chanlocs.labels})));
        [found,idx] = ismember(string(chanNames),labels);
        assert(all(found) && numel(labels)==62,'Missing, duplicate or unrecognized EEG channel labels.');
        data = data(idx,:);

        roiRows = cellfun(@(v) v(:).', regionChannels, 'UniformOutput', false);
        allIdx  = unique([roiRows{:}]);
        if any(allIdx<1) || any(allIdx>nCh)
            error('ROI index out of range.');
        end

        assert(sum(cellfun(@numel,regionChannels))==numel(allIdx), 'Overlapping ROI assignments.');
        gfp  = std(data, 1, 1);
        seqG = uint8(diff(gfp,1,2) > 0);

        seqR = cell(nRegions,1);
        for r = 1:nRegions
            rgfp    = std(data(regionChannels{r},:), 1, 1);
            seqR{r} = uint8(diff(rgfp,1,2) > 0);
        end

        assert(any(seqG) && ~all(seqG) && all(cellfun(@(v) any(v) && ~all(v),seqR)), ...
            'Insufficient variation in the field-power trajectory.');
        for a = 1:nRegions
            for b = a+1:nRegions
                if isequal(seqR{a}, seqR{b})
                    warning('ROI pair (%d,%d) identical; STIBS = 0 for that pair.', a, b);
                end
            end
        end

        countsG_all = get_word_counts_all_m(seqG, m_values);
        countsR_all = cell(nRegions,1);
        for r = 1:nRegions
            countsR_all{r} = get_word_counts_all_m(seqR{r}, m_values);
        end

        preG = struct('R',{cell(1,numel(m_values))}, 'P',{cell(1,numel(m_values))});
        preR = cell(nRegions,1);

        QC = struct();
        QC.M            = m_values(:).';
        QC.GlobalSeqLen = numel(seqG);
        QC.GlobalOcc    = mean(seqG==1);
        QC.ROISeqLen    = cellfun(@numel, seqR);
        QC.ROIOcc       = cellfun(@(s)mean(s==1), seqR);

        for r = 1:nRegions
            preR{r} = struct('R',{cell(1,numel(m_values))}, 'P',{cell(1,numel(m_values))});
        end

        for mi = 1:numel(m_values)
            m = m_values(mi);
            cG = double(countsG_all{mi}); tG = sum(cG);
            if tG == 0
                PG = zeros(2^m,1); RG = NaN(2^m,1);
            else
                PG = cG / tG; RG = tiedrank(-PG);
            end
            preG.P{mi} = PG; preG.R{mi} = RG;
            QC.GlobalWord(mi).m       = m;
            QC.GlobalWord(mi).Support = nnz(PG>0);
            QC.GlobalWord(mi).Entropy = entropy_shannon(PG);

            for r = 1:nRegions
                cR = double(countsR_all{r}{mi}); tR = sum(cR);
                if tR == 0
                    PR = zeros(2^m,1); RR = NaN(2^m,1);
                else
                    PR = cR / tR; RR = tiedrank(-PR);
                end
                preR{r}.P{mi} = PR; preR{r}.R{mi} = RR;
                QC.ROIWord(r,mi).m       = m;
                QC.ROIWord(r,mi).Support = nnz(PR>0);
                QC.ROIWord(r,mi).Entropy = entropy_shannon(PR);
            end
        end

        maxLagIAT = max(1, round(2*Fs));
        [Te_per_m, tau_meta] = ess_by_block_multi( ...
            uint8(seqG==1), cellfun(@(s)uint8(s==1), seqR,'UniformOutput',false), ...
            m_values, maxLagIAT,capNonoverlap);

        effPatterns = zeros(size(m_values));
        for mi = 1:numel(m_values)
            k_list = zeros(1,nRegions+1);
            k_list(1) = effective_pattern_count_from_probs(preG.P{mi},0.95);
            for r = 1:nRegions
                k_list(r+1) = effective_pattern_count_from_probs(preR{r}.P{mi},0.95);
            end
            effPatterns(mi) = max(k_list);
        end

        admissible = (Te_per_m ./ max(effPatterns,1)) > minExpectedCnt;
        m_eff      = m_values(admissible);
        if isempty(m_eff)
            warning('No admissible m (Te/effPatterns <= %d). Subject skipped.', minExpectedCnt);
            results(subjIdx).SubjectID = fname;
            results(subjIdx).Fs        = Fs;
            results(subjIdx).Analysis  = struct();
            results(subjIdx).Meta      = struct('ROI',{regionNames}, 'QC', QC, ...
                'm_adequacy', struct('Te_per_m', Te_per_m, 'effPatterns', effPatterns, ...
                                     'admissible_m', m_eff, 'tau_meta', tau_meta));
            continue;
        end

        preG_eff = slice_precomputed(preG, m_values, m_eff);
        preR_eff = cell(nRegions,1);
        for r = 1:nRegions
            preR_eff{r} = slice_precomputed(preR{r}, m_values, m_eff);
        end

        subjBase        = make_subject_seed(rngSeed, fname);
        baseSeedShared  = subjBase + 9973;

        [g_z, g_z_robust, g_mu_obs, g_mu_null, g_sd_null, g_diag, g_S_used, g_sd_obs] = ...
            compute_stnri_shuffle_effz(seqG, m_eff, numSurrogates, useParallel, ...
                                       preG_eff, baseSeedShared, SeqMC, 'global');

        braSTIBS = struct();
        for j = 1:numel(m_eff)
            m = m_eff(j);
            Mtx = NaN(nRegions); for a=1:nRegions, Mtx(a,a)=0; end
            for a = 1:nRegions
                for b = a+1:nRegions
                    d = compute_stibs_distance_precomputed(preR_eff{a}.R{j}, preR_eff{a}.P{j}, ...
                                                           preR_eff{b}.R{j}, preR_eff{b}.P{j}, m);
                    Mtx(a,b) = d; Mtx(b,a) = d;
                end
            end
            braSTIBS.(sprintf('m%d',m)) = Mtx;
        end

        bra_z         = zeros(nRegions, numel(m_eff));
        bra_z_robust  = zeros(nRegions, numel(m_eff));
        bra_mu_obs    = zeros(nRegions, numel(m_eff));
        bra_mu_null   = zeros(nRegions, numel(m_eff));
        bra_sd_null   = zeros(nRegions, numel(m_eff));
        bra_sd_obs    = zeros(nRegions, numel(m_eff));
        bra_diag      = struct('Delta_IQR', zeros(nRegions,numel(m_eff)), ...
                               'Delta_median', zeros(nRegions,numel(m_eff)), ...
                               'sd_d', zeros(nRegions,numel(m_eff)), ...
                               'sd_d_w95', zeros(nRegions,numel(m_eff)), ...
                               'mu_d', zeros(nRegions,numel(m_eff)), ...
                               'z_robust', zeros(nRegions,numel(m_eff)), ...
                               'S_used', zeros(nRegions,1));
        for r = 1:nRegions
            [z_r, zrob_r, muo_r, mun_r, sdn_r, diag_r, S_used_r, sdobs_r] = ...
                compute_stnri_shuffle_effz(seqR{r}, m_eff, numSurrogates, useParallel, ...
                                           preR_eff{r}, baseSeedShared, SeqMC, 'roi');
            bra_z(r,:)          = z_r;
            bra_z_robust(r,:)   = zrob_r;
            bra_mu_obs(r,:)     = muo_r;
            bra_mu_null(r,:)    = mun_r;
            bra_sd_null(r,:)    = sdn_r;
            bra_sd_obs(r,:)     = sdobs_r;

            bra_diag.Delta_IQR(r,:)    = diag_r.Delta_IQR;
            bra_diag.Delta_median(r,:) = diag_r.Delta_median;
            bra_diag.sd_d(r,:)         = diag_r.sd_d;
            bra_diag.sd_d_w95(r,:)     = diag_r.sd_d_w95;
            bra_diag.mu_d(r,:)         = diag_r.mu_d;
            bra_diag.z_robust(r,:)     = diag_r.z_robust;
            bra_diag.S_used(r)         = S_used_r;
        end

        analysis_m = struct();
        for j = 1:numel(m_eff)
            m = m_eff(j);
            fld = sprintf('m%d',m);
            analysis_m.(fld) = struct( ...
                'GlobalSTNRI',                 g_mu_obs(j), ...
                'GlobalSTNRI_sd',              g_sd_obs(j), ...
                'GlobalSTNRI_EffZ',            g_z(j), ...
                'GlobalSTNRI_EffZ_robust',     g_z_robust(j), ...
                'braSTNRI_values',             bra_mu_obs(:,j).', ...
                'braSTNRI_sd_values',          bra_sd_obs(:,j).', ...
                'braSTNRI_EffZ_values',        bra_z(:,j).', ...
                'braSTNRI_EffZ_robust_values', bra_z_robust(:,j).', ...
                'braSTIBS_matrix',             braSTIBS.(fld) );
        end

        MetaZ = struct();
        MetaZ.m_values            = m_eff;
        MetaZ.Global_mu_obs       = g_mu_obs;
        MetaZ.Global_mu_null      = g_mu_null;
        MetaZ.Global_sd_null      = g_sd_null;
        MetaZ.Global_sd_obs       = g_sd_obs;
        MetaZ.Global_Delta_IQR    = g_diag.Delta_IQR;
        MetaZ.Global_Delta_median = g_diag.Delta_median;
        MetaZ.Global_sd_d         = g_diag.sd_d;
        MetaZ.Global_sd_d_w95     = g_diag.sd_d_w95;
        MetaZ.Global_mu_d         = g_diag.mu_d;
        MetaZ.Global_z_robust     = g_z_robust;
        MetaZ.Global_S_used       = g_S_used;

        MetaZ.bra_mu_obs          = bra_mu_obs;
        MetaZ.bra_mu_null         = bra_mu_null;
        MetaZ.bra_sd_null         = bra_sd_null;
        MetaZ.bra_sd_obs          = bra_sd_obs;
        MetaZ.bra_Delta_IQR       = bra_diag.Delta_IQR;
        MetaZ.bra_Delta_median    = bra_diag.Delta_median;
        MetaZ.bra_sd_d            = bra_diag.sd_d;
        MetaZ.bra_sd_d_w95        = bra_diag.sd_d_w95;
        MetaZ.bra_mu_d            = bra_diag.mu_d;
        MetaZ.bra_z_robust        = bra_diag.z_robust;
        MetaZ.bra_S_used          = bra_diag.S_used;

        MetaZ.entropyOffsetFraction = 0.05;
        MetaZ.nullModel           = 'shuffle (occupancy-preserving)';
        MetaZ.STNRI_definition    = 'STNRI = mean of D(Y, shuffled(Y)) over surrogates';
        MetaZ.STNRI_estimator     = 'Monte Carlo: mean over surrogates of D(obs, shuffled(obs)); sd reported separately';
        MetaZ.zDefinition         = 'Paired EffZ = mean(D(obs,s1)-D(s1,s2))/std(D(obs,s1)-D(s1,s2))';
        MetaZ.zRobustDefinition   = 'EffZ using winsorized SD at 95%';
        MetaZ.ESS_maxLag          = maxLagIAT;
        MetaZ.SeqMC               = SeqMC;
        MetaZ.rngSeed_global      = rngSeed;
        MetaZ.subjBaseSeed        = subjBase;

        results(subjIdx).SubjectID = fname;
        results(subjIdx).Fs        = Fs;
        results(subjIdx).Analysis  = analysis_m;
        results(subjIdx).Meta      = struct( ...
            'ROI',{regionNames}, 'QC', QC, ...
            'm_adequacy', struct('Te_per_m', Te_per_m, 'effPatterns', effPatterns, ...
                                 'admissible_m', m_eff, 'tau_meta', tau_meta), ...
            'Z_Normalization', MetaZ);

        fprintf('Recording %d: admissible m = %s, global surrogates = %d.\n',subjIdx,mat2str(m_eff),g_S_used);

    catch ME
        warning('Failed %s: %s', fname, ME.message);
        results(subjIdx).SubjectID = [fname,'_FAILED'];
        results(subjIdx).Fs        = NaN;
        results(subjIdx).Analysis  = struct('Error',true,'Message',ME.message);
        results(subjIdx).Meta      = struct();
    end
end

assert(any(arrayfun(@(a) isfield(a.Analysis,'m4'),results)), ...
    'No valid primary STIBS estimates were produced.');
save(outFileName, 'results', 'selectionIndex', 'regionNames', 'm_values','-v7.3');
fprintf('\nSaved: %s\n', outFileName);

end

function [regionNames, regionChannels] = define_rois_62ch_custom()
    regionNames = {'Left Frontal','Right Frontal','Left Temporal','Fronto-Central', ...
                   'Right Temporal','Left Parietal','Centro-Parietal','Right Parietal','Parieto-Occipital'};
    regionChannels = { ...
        [4,6,7,8,9], ...
        [5,11,12,13,14], ...
        [15,16,17,24,25,26], ...
        [18,19,20,27,28,29], ...
        [21,22,23,30,31,32], ...
        [33,34,35,42,43,44], ...
        [36,37,38,45,46,47], ...
        [39,40,41,48,49,50], ...
        [53,54,55,59,60,61]};
end

function countsCell = get_word_counts_all_m(seq, m_values)
    b = uint32(seq(:)' ~= 0);
    m_values = m_values(:).';
    assert(all(diff(m_values)>0) && all(m_values<=numel(b)), ...
        'Word lengths must increase and must not exceed the sequence length.');
    assert(all(isfinite(m_values)) && all(m_values>=1) && all(m_values<=24) && all(m_values==floor(m_values)), ...
        'm must be integers in [1,24].');
    M = numel(m_values);
    countsCell = cell(1, M);
    if isempty(m_values), return; end
    % Build overlapping words from prefix codes and count each length once.
    L = numel(b);
    codes = zeros(1,L,'uint32');
    for k = 1:m_values(end)
        codes = bitshift(codes,1) + b(k:L);
        if ismember(k,m_values)
            countsCell{m_values==k} = uint32(accumarray(double(codes(:))+1,1,[2^k 1]));
        end
        if isempty(codes), break; end
        codes = codes(1:end-1);
    end
end

function [Te_per_m, tau_meta] = ess_by_block_multi(seq_global_state, seq_roi_states, m_values, maxLag,capNonoverlap)
    seqs = [{seq_global_state}, seq_roi_states(:)'];
    nSeq = numel(seqs);
    tau_IPS  = zeros(1, nSeq);
    tau_runs = zeros(1, nSeq);
    for i = 1:nSeq
        x = double(seqs{i}(:) ~= 0);
        n = numel(x);
        if n < 3
            tau_IPS(i) = 1;
        else
            xc = x - mean(x);
            [gamma0, gamma] = autocov_biased_xcov(xc, min(maxLag, n-2));
            if gamma0 <= 0
                tau_IPS(i) = 1;
            else
                K = numel(gamma);
                G0 = gamma0;
                if K >= 1, G0 = G0 + gamma(1); end
                if G0 <= 0
                    tau_IPS(i) = 1;
                else
                    S = G0;
                    pairIdx = 1;
                    while (2*pairIdx + 1) <= K
                        ps = gamma(2*pairIdx) + gamma(2*pairIdx + 1);
                        if ps < 0, break; end
                        S = S + ps;
                        pairIdx = pairIdx + 1;
                    end
                    tau_IPS(i) = max(1, -1 + 2*S/max(gamma0, eps));
                end
            end
        end
        if n < 3
            tau_runs(i) = 1;
        else
            b  = [1; 1 + find(diff(x) ~= 0); numel(x) + 1];
            ln = diff(b);
            if isempty(ln)
                tau_runs(i) = 1;
            else
                tau_runs(i) = max(1, round(median(ln)));
            end
        end
    end
    tau_cons = max( max(tau_IPS), max(tau_runs) );
    Ls   = cellfun(@numel, seqs); Lmin = min(Ls);

    Nwin_sliding    = max(0, Lmin - m_values + 1);
    Nwin_nonoverlap = floor(Lmin ./ m_values);

    Te_sliding    = arrayfun(@(N) floor(N / max(1, tau_cons)), Nwin_sliding);
    Te_nonoverlap = Nwin_nonoverlap;

    Te_per_m = Te_sliding;
    if capNonoverlap, Te_per_m = min(Te_per_m, Te_nonoverlap); end
    tau_meta = struct('tauPerSeq_IPS', tau_IPS, 'tauPerSeq_Runs', tau_runs, ...
                      'tauConservative', tau_cons, 'Lmin', Lmin, 'capNonoverlap',capNonoverlap);
end

function [gamma0, gamma] = autocov_biased_xcov(x, K)
    if K < 1
        gamma0 = sum(x.^2)/numel(x); gamma = [];
        return;
    end
    [c,lags] = xcov(x, K, 'biased');
    gamma0   = c(lags==0);
    gamma    = c(lags>0).';
end

function k = effective_pattern_count_from_probs(P, cumProb)
    P = double(P(:));
    if ~any(P>0)
        k = numel(P); return;
    end
    Ps = sort(P, 'descend'); cs = cumsum(Ps);
    idx = find(cs >= min(max(cumProb, eps), 1), 1, 'first');
    if isempty(idx), idx = numel(P); end
    k = max(1, idx);
end

% Shannon-entropy-weighted rank-order distance over binary word distributions (Wan et al., 2024).
function D = compute_stibs_distance_precomputed(r1, p1, r2, p2, m)
    if any(isnan(r1)) || any(isnan(r2))
        D = NaN; return;
    end
    K = 2^m;
    p1 = double(p1(:)); p2 = double(p2(:));
    r1 = double(r1(:)); r2 = double(r2(:));

    [Fw, ~] = entropy_weight(p1, p2);
    rd = abs(r1 - r2);
    D  = sum(rd .* Fw) / (K - 1);
end

function preSel = slice_precomputed(preAll, m_all, m_sel)
    preSel = struct('R',{cell(1,numel(m_sel))}, 'P',{cell(1,numel(m_sel))});
    for j = 1:numel(m_sel)
        mi = find(m_all==m_sel(j),1,'first');
        if isempty(mi), error('m=%d not found in precomputed arrays.', m_sel(j)); end
        preSel.R{j} = preAll.R{mi};
        preSel.P{j} = preAll.P{mi};
    end
end

function [z, z_robust, mu_obs, mu_null, sd_null, diagout, S_used, sd_obs] = ...
    compute_stnri_shuffle_effz(seq, m_values, S_max, useParallel, pre, baseSeed, SeqMC, role)
    if nargin < 8 || isempty(role), role = 'global'; end
    if isempty(m_values)
        z=[]; z_robust=[]; mu_obs=[]; mu_null=[]; sd_null=[]; diagout=struct(); S_used=0; sd_obs=[]; return;
    end

    if strcmpi(role,'roi')
        Smin_role = max(SeqMC.minIter, SeqMC.Smin_roi);
    else
        Smin_role = max(SeqMC.minIter, SeqMC.Smin_global);
    end

    s = uint8(seq(:)'~=0); L = numel(s);
    M = numel(m_values);
    S_max = max(1, S_max);

    Dobs  = zeros(S_max, M);
    Dnull = zeros(S_max, M);

    last_z   = NaN(1,M);
    S_used   = 0;
    consecOK = 0;

    if useParallel
        chunk = max(1, SeqMC.checkEvery);
        for startK = 1:chunk:S_max
            stopK = min(startK + chunk - 1, S_max);
            Kidx  = startK:stopK;
            Dobs_chunk  = zeros(numel(Kidx), M);
            Dnull_chunk = zeros(numel(Kidx), M);

            parfor ii = 1:numel(Kidx)
                k = Kidx(ii);
                rs1 = RandStream('mrg32k3a','Seed', baseSeed + 2*k - 1);
                rs2 = RandStream('mrg32k3a','Seed', baseSeed + 2*k);
                idx1 = randperm(rs1, L);
                idx2 = randperm(rs2, L);
                s1 = s(idx1); s2 = s(idx2);

                [R1,P1] = get_word_stats_simple_allM(s1, m_values);
                [R2,P2] = get_word_stats_simple_allM(s2, m_values);

                row_obs  = zeros(1,M);
                row_null = zeros(1,M);
                for j = 1:M
                    m = m_values(j);
                    row_obs(j)  = compute_stibs_distance_precomputed(pre.R{j}, pre.P{j}, R1{j}, P1{j}, m);
                    row_null(j) = compute_stibs_distance_precomputed(R1{j}, P1{j}, R2{j}, P2{j}, m);
                end
                Dobs_chunk(ii,:)  = row_obs;
                Dnull_chunk(ii,:) = row_null;
            end

            Dobs (Kidx,:) = Dobs_chunk;
            Dnull(Kidx,:) = Dnull_chunk;
            S_used = stopK;

            if SeqMC.enable && (S_used >= max(Smin_role, chunk))
                [stop_ok, consecOK, last_z] = local_check_stop(Dobs, Dnull, S_used, last_z, SeqMC, consecOK, role);
                if stop_ok, break; end
            end
        end
    else
        for k = 1:S_max
            rs1 = RandStream('mrg32k3a','Seed', baseSeed + 2*k - 1);
            rs2 = RandStream('mrg32k3a','Seed', baseSeed + 2*k);
            idx1 = randperm(rs1, L);
            idx2 = randperm(rs2, L);
            s1 = s(idx1); s2 = s(idx2);

            [R1,P1] = get_word_stats_simple_allM(s1, m_values);
            [R2,P2] = get_word_stats_simple_allM(s2, m_values);

            for j = 1:M
                m = m_values(j);
                Dobs(k,j)  = compute_stibs_distance_precomputed(pre.R{j}, pre.P{j}, R1{j}, P1{j}, m);
                Dnull(k,j) = compute_stibs_distance_precomputed(R1{j}, P1{j}, R2{j}, P2{j}, m);
            end
            S_used = k;

            if SeqMC.enable && (mod(k, SeqMC.checkEvery)==0) && (k >= Smin_role)
                [stop_ok, consecOK, last_z] = local_check_stop(Dobs, Dnull, S_used, last_z, SeqMC, consecOK, role);
                if stop_ok, break; end
            end
        end
    end

    Dobs  = Dobs(1:S_used,:);
    Dnull = Dnull(1:S_used,:);

    mu_obs  = mean(Dobs,  1, 'omitnan');
    mu_null = mean(Dnull, 1, 'omitnan');
    sd_null = std( Dnull, 0, 1, 'omitnan');
    sd_obs  = std( Dobs,  0, 1, 'omitnan');

    Delta        = Dobs - Dnull;
    mu_d         = mean(Delta, 1, 'omitnan');
    sd_d         = std( Delta, 0, 1, 'omitnan');

    Delta_IQR    = iqr(Delta,1);
    Delta_median = median(Delta,1,'omitnan');
    sd_d_w95     = winsor_std(Delta, 0.05);

    z        = mu_d ./ max(sd_d, SeqMC.epsv);
    z_robust = mu_d ./ max(sd_d_w95, SeqMC.epsv);

    diagout = struct('Delta_IQR', Delta_IQR, ...
                     'Delta_median', Delta_median, ...
                     'sd_d', sd_d, ...
                     'sd_d_w95', sd_d_w95, ...
                     'mu_d', mu_d, ...
                     'z_robust', z_robust);

    % Sequential Monte Carlo stopping rule using normal-consistent robust SD (1.4826 * MAD).
    function [stop_ok, consecOK, last_z] = local_check_stop(Dobs_all, Dnull_all, S_used_now, last_z_in, SeqMC, consecOK_in, role_in)
        Delta_now = Dobs_all(1:S_used_now,:) - Dnull_all(1:S_used_now,:);
        mu_d_now  = mean(Delta_now, 1, 'omitnan');
        sd_d_now  = std( Delta_now, 0, 1, 'omitnan');
        z_now     = mu_d_now ./ max(sd_d_now, SeqMC.epsv);

        zn       = abs(z_now(isfinite(z_now)));
        med_a    = median(zn);
        scaleN   = 1.4826;
        mad_a    = scaleN * mad(zn, 1);
        denom    = max([SeqMC.epsv, med_a, mad_a]);

        relChange = Inf;
        if all(isfinite(last_z_in))
            relChange = max(abs(z_now - last_z_in),[],'omitnan') / denom;
        end

        sd_rob = scaleN * mad(Delta_now, 1, 1);
        target = SeqMC.c_mu .* max(abs(mu_d_now), SeqMC.tauMu);
        S_need = ceil( (sd_rob ./ max(target, SeqMC.epsv)).^2 );

        if strcmpi(role_in,'roi')
            minIter_role = max(SeqMC.minIter, SeqMC.Smin_roi);
        else
            minIter_role = max(SeqMC.minIter, SeqMC.Smin_global);
        end

        se_mu   = sd_d_now / sqrt(S_used_now);
        guardOK = all(se_mu <= SeqMC.seDeltaThresh | isnan(se_mu));

        pass_now = (S_used_now >= max(minIter_role, max(S_need))) && (relChange < SeqMC.relChangeZ) && guardOK;

        if pass_now
            consecOK_out = consecOK_in + 1;
        else
            consecOK_out = 0;
        end

        stop_ok  = consecOK_out >= max(1, SeqMC.consecReq);
        consecOK = consecOK_out;
        last_z   = z_now;
    end
end

function [Rcell, Pcell] = get_word_stats_simple_allM(seq, m_values)
    countsCell = get_word_counts_all_m(seq, m_values);
    M = numel(m_values);
    Rcell = cell(1,M); Pcell = cell(1,M);
    for j = 1:M
        m = m_values(j);
        c = double(countsCell{j}); t = sum(c);
        if t == 0
            Pcell{j} = zeros(2^m,1); Rcell{j} = NaN(2^m,1);
        else
            Pcell{j} = c/t; Rcell{j} = tiedrank(-Pcell{j});
        end
    end
end

function [Fw, totent] = entropy_weight(p1, p2)
    p1 = double(p1(:)); p2 = double(p2(:));
    K  = numel(p1);
    entsum = zeros(K,1);
    m1 = p1 > 0; m2 = p2 > 0;
    supp = (p1 + p2) > 0;

    entsum(m1) = entsum(m1) - p1(m1).*log(p1(m1));
    entsum(m2) = entsum(m2) - p2(m2).*log(p2(m2));
    % Supplement S1.6 regularizes only words observed in at least one sequence.
    assert(any(supp),'At least one word must have positive probability.');
    entsum(supp) = entsum(supp) + 0.05*mean(entsum(supp));
    totent = sum(entsum);
    if totent>0
        Fw = entsum/totent;
    else
        Fw = double(supp)/nnz(supp);
    end
end

function H = entropy_shannon(P)
    P = double(P(:));
    m = P>0;
    if any(m)
        H = -sum(P(m).*log(P(m)));
    else
        H = 0;
    end
end

function s = winsor_std(X, alpha)
    if nargin < 2, alpha = 0.05; end
    a2 = alpha/2;
    P  = prctile(X, [100*a2, 100*(1-a2)], 1);
    L  = P(1,:); U = P(2,:);
    Xw = min(max(X, L), U);
    s  = std(Xw, 0, 1, 'omitnan');
end

function seed = make_subject_seed(rngSeed, fname)
    % A fixed filename maps to the same stream even if batch membership changes.
    seed = double(rngSeed);
    for c = double(char(fname))
        seed = mod(257*seed+c,2^31-1);
    end
    seed = max(1, floor(seed));
end
