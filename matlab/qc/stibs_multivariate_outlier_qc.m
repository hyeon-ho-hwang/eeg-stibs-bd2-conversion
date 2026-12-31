% stibs_multivariate_outlier_qc.m
% Group-wise univariate (zMAD) and multivariate Robust Mahalanobis Distance (RMD)
% outlier quality control with pair-count-aware correlation shrinkage, nearest-SPD
% projection, and median-matched chi-square threshold calibration.

% This group-dependent report is descriptive only. Do not use it to filter ML inputs.
function stibs_multivariate_outlier_qc(rmdFDRq)
warning('QC:GroupDependent', 'Group-wise QC is unsuitable for filtering cross-validation data.');

filePath  = fullfile('data', 'features', 'stibs_features.xlsx');
sheetName = 1;
idVar     = 'ID';
groupVar  = 'Group';

zmadThresh = 3.5;
subjOutlierRatioThr = 0.20;

groupFlagCapRatio = 0.05;

minValidVarRatio = 0.60;

madFloorFracOfMedian = 0.01;
nearConstFracOfMed   = 0.05;

minEffVarsAbs  = 5;
minEffVarsFrac = 0.10;

rmdMinObsPerVar   = 5;
rmdLambda0Factor  = 1e-3;
rmdMaxRegIter     = 6;
rmdAlpha          = 0.99;

rmdInlierMinBase   = 15;

if nargin<1, rmdFDRq = []; end
if ~isempty(rmdFDRq)
    validateattributes(rmdFDRq,{'numeric'},{'scalar','>',0,'<',1});
end

rmdMinPairsForCorr       = 10;
rmdGlobalCorrQuantile    = 0.50;
rmdMaxAbsCorr            = 0.98;
rmdNearestSPD_EpsEig     = 1e-8;
rmdNearestSPD_MaxIter    = 3;

assert(exist(filePath,'file')==2, 'Input file not found: %s', filePath);

try
    opts = detectImportOptions(filePath, 'Sheet', sheetName, 'VariableNamingRule','preserve');
    opts = setvartype(opts,idVar,'string');
    try
        opts = setvaropts(opts, opts.VariableNames, 'TreatAsMissing', ...
            {'', 'NA', 'NaN', 'nan', 'N/A', 'NULL', 'Inf','-Inf','inf','-inf','--'});
    catch
    end
    T = readtable(filePath, opts);
catch
    T = readtable(filePath, 'Sheet', sheetName, 'PreserveVariableNames', true);
end

allVars = T.Properties.VariableNames;

assert(ismember(idVar, allVars),    'ID variable (%s) is missing.', idVar);
assert(ismember(groupVar, allVars), 'Group variable (%s) is missing.', groupVar);

idRaw = T.(idVar);
assert(~any(ismissing(idRaw)), 'ID contains missing values.');
idAsStr = strtrim(string(idRaw));
assert(numel(unique(idAsStr))==height(T), 'Duplicate IDs detected.');

groupRaw = T.(groupVar);
assert(~any(ismissing(groupRaw)), 'Group variable contains missing values.');
Gorig = strtrim(string(groupRaw));

[Gc, ~, gnum] = unique(Gorig, 'stable');
T.QC_GroupNum = gnum;
grpVals = unique(gnum)';
groupMap = table(Gc, grpVals', 'VariableNames', {'GroupLabel','GroupNum'});

varMask = strcmp(allVars,'GlobalSTNRI') | startsWith(allVars,{'braSTNRI_values_','braSTIBS_matrix_'});
assert(nnz(varMask)==46, 'Expected 46 spatiotemporal EEG features.');
varNames = allVars(varMask);
assert(~isempty(varNames), 'No analysis columns found.');

X = nan(height(T), numel(varNames));
for j = 1:numel(varNames)
    X(:,j) = coerceColumnToDouble(T.(varNames{j}));
end
X(~isfinite(X)) = NaN;

[fp, fn, ~] = fileparts(filePath);
reportFile = fullfile(fp, [fn, '_QC_Report.xlsx']);
assert(~isfile(reportFile), 'Archive the previous QC report before running again.');

Kz = 0.674489750196082;
pTotal = numel(varNames);
minEffVars = max(minEffVarsAbs, ceil(minEffVarsFrac * pTotal));

nTotal         = height(T);

summaryByGroup = cell(numel(grpVals),1);
flaggedRowsAll = table();
auditRows      = table();

fprintf('Total N = %d, Groups = %s\n', nTotal, mat2str(grpVals));

for g = 1:numel(grpVals)
    gval = grpVals(g);
    idxG = (T.QC_GroupNum==gval);
    Xg   = X(idxG,:); nG = sum(idxG);
    grpLabelThis = groupMap.GroupLabel(groupMap.GroupNum==gval);

    if nG==0
        warning('Group %s has no rows. Skipped.', string(grpLabelThis));
        continue;
    end

    medG = median(Xg, 1, 'omitnan');
    madG = median(abs(Xg - medG), 1, 'omitnan');

    madInvalid = (madG==0) | isnan(madG);
    madPos = madG(~madInvalid & isfinite(madG));
    if isempty(madPos)
        medMAD = 0;
        madFloor = 1e-12;
    else
        medMAD  = median(madPos, 'omitnan');
        madFloor = max(1e-12, madFloorFracOfMedian * medMAD);
    end
    nearConstThr = max(1e-6, nearConstFracOfMed * max(medMAD, 0));
    lowVar = madG < nearConstThr;
    madInvalid = madInvalid | lowVar;

    madDen = madG; madDen(~isfinite(madDen)) = 1;
    madDen = max(madDen, madFloor);

    zmad = Kz * (Xg - medG) ./ madDen;
    zmad(:, madInvalid) = NaN;

    varValid   = ~isnan(zmad);
    varOutlier = varValid & (abs(zmad) > zmadThresh);

    outlierCount   = sum(varOutlier, 2);
    totalVarsValid = sum(varValid, 2);
    denom_z        = max(totalVarsValid, 1);
    outlierRatio   = outlierCount ./ denom_z;

    tmpAbs = abs(zmad); tmpAbs(~varValid) = 0;
    meanAbsZMAD = sum(tmpAbs, 2) ./ denom_z;

    zeroValid = (totalVarsValid == 0);
    outlierRatio(zeroValid)  = NaN;
    meanAbsZMAD(zeroValid)   = NaN;

    pEff = sum(~madInvalid);

    varDiag = table;
    varDiag.VarName       = string(varNames(:));
    varDiag.Median        = medG(:);
    varDiag.MAD           = madG(:);
    varDiag.IsMADInvalid  = madInvalid(:);
    varDiag.IsNearConst   = lowVar(:);
    varDiag.IncludedInZ   = ~madInvalid(:);
    varDiag.NonNaNCount   = sum(~isnan(Xg), 1).';
    varDiag.NaNRatio      = (nG - varDiag.NonNaNCount) ./ max(nG,1);
    varDiag.IncludedInRMD = false(numel(varNames),1);

    if pEff < minEffVars
        capN = floor(groupFlagCapRatio * nG);
        pvc  = 0;

        summary = table;
        summary.(idVar)            = T.(idVar)(idxG);
        summary.GroupLabel         = repmat(grpLabelThis, nG, 1);
        summary.GroupNum           = repmat(gval, nG, 1);
        summary.OutlierVars        = outlierCount;
        summary.TotalVars          = totalVarsValid;
        summary.ValidVarRatio      = nan(nG,1);
        summary.ValidVarRatio_RMD  = nan(nG,1);
        summary.OutlierRatio       = outlierRatio;
        summary.MeanAbsZMAD        = meanAbsZMAD;
        summary.RMD                = nan(nG,1);
        summary.RMD_Thr            = nan(nG,1);
        summary.RMD_DoF            = zeros(nG,1);
        summary.RMD_p              = nan(nG,1);
        summary.IsRMDOutlier       = false(nG,1);
        summary.IsRMDOutlier_FDR   = false(nG,1);
        summary.FlagByInvalid    = false(nG,1);
        summary.FlagByRatio      = false(nG,1);
        summary.FlagByRMD        = false(nG,1);
        summary.FlagByLowRMDDims = false(nG,1);
        summary.Info_LowRMDDims    = false(nG,1);
        summary.Info_LowInfoGroup  = true(nG,1);
        summary.FlagCandidate    = false(nG,1);
        summary.Flagged        = false(nG,1);
        summary.PrimaryReason      = repmat("", nG, 1);
        summary.CapN               = repmat(capN, nG, 1);
        summary.CapNote            = repmat(string(sprintf('Low-information group: pEff=%d < minEffVars=%d; no flags applied.', pEff, minEffVars)), nG, 1);
        summary.pEff               = repmat(pEff, nG, 1);
        summary.pvc                = repmat(pvc,  nG, 1);

        summaryByGroup{g} = summary;

        writeVarDiagnostics(reportFile, grpLabelThis, gval, varDiag);

        auditRows = [auditRows; table(grpLabelThis, gval, nG, pEff, minEffVars, ...
            0, floor(groupFlagCapRatio * nG), 0, 0, 0, pvc, NaN, ...
            'VariableNames', {'GroupLabel','GroupNum','N','pEff','MinEffVars','NumCandidates','CapN','NumFlagged','NumForced','NumCapped','pvc','RMD_ThrSummary'})];

        fprintf('Group %s: n=%d, pEff=%d < %d; no flags.\n', string(grpLabelThis), nG, pEff, minEffVars);
        continue;
    end

    validVarRatio_zMAD = totalVarsValid ./ max(pEff, 1);

    colCount   = sum(~isnan(zmad), 1);
    validColsR = (~madInvalid) & (colCount >= rmdMinObsPerVar);
    Z = zmad(:, validColsR); pvc = size(Z,2);

    if pvc==0
        RMD      = inf(nG,1);
        RMD_thr  = nan(nG,1);
        RMD_p    = nan(nG,1);
        m_i      = zeros(nG,1);
        validVarRatio_RMD = nan(nG,1);
    else
        totalVarsValid_RMD = sum(~isnan(Z), 2);
        validVarRatio_RMD  = totalVarsValid_RMD ./ max(pvc, 1);

        baseInliers = (~isnan(outlierRatio)) ...
                   & (validVarRatio_RMD >= minValidVarRatio) ...
                   & (outlierRatio < subjOutlierRatioThr);
        Zcov = Z(baseInliers, :);

        useInliers = (size(Zcov, 1) >= rmdInlierMinBase);
        ZforCov = Z; if useInliers, ZforCov = Zcov; end

        [Craw, Npairs] = pairwiseNanCovSample(ZforCov);

        Creg = sanitizeCovarianceForRMD( ...
            Craw, Npairs, ...
            rmdLambda0Factor, rmdMaxRegIter, ...
            rmdMinPairsForCorr, rmdGlobalCorrQuantile, rmdMaxAbsCorr, ...
            rmdNearestSPD_EpsEig, rmdNearestSPD_MaxIter);

        RMD = nan(nG,1); m_i = zeros(nG,1);
        for ii = 1:nG
            obs = ~isnan(Z(ii,:));
            m   = sum(obs); m_i(ii) = m;
            if m >= 2
                Csub = Creg(obs,obs);
                [R, pflag] = chol(Csub);
                if pflag ~= 0
                    ridgeVal = max(1e-8, 1e-6 * mean(diag(Csub)));
                    for rIt = 1:10
                        [R, pflag] = chol(Csub + ridgeVal * eye(m));
                        if pflag == 0, break; end
                        ridgeVal = ridgeVal * 10;
                    end
                end
                if pflag == 0
                    yi = Z(ii,obs).';
                    z  = R' \ yi;
                    RMD(ii) = norm(z);
                else
                    RMD(ii) = Inf;
                end
            else
                RMD(ii) = Inf;
            end
        end

        RMD_thr = nan(nG,1);
        RMD_p   = nan(nG,1);
        finiteMask = isfinite(RMD) & (m_i >= 2);
        if any(finiteMask)
            inlierFinMask = finiteMask & baseInliers;
            pooledScale = NaN;
            if any(inlierFinMask)
                chiMedVec = arrayfun(@(k) chi2inv_local(0.5, k), m_i(inlierFinMask));
                pooledScale = median((RMD(inlierFinMask).^2) ./ max(chiMedVec, eps), 'omitnan');
                if ~isfinite(pooledScale) || pooledScale <= 0
                    pooledScale = 1.0;
                end
            end

            mu = unique(m_i(finiteMask));
            for uu = mu(:).'
                idxAll = finiteMask & (m_i==uu);
                idxIn  = idxAll & baseInliers;
                d2_all = RMD(idxAll).^2;
                if any(idxIn) && sum(idxIn) >= 15
                    d2_in = RMD(idxIn).^2;
                    s = median(d2_in, 'omitnan') / chi2inv_local(0.5, uu);
                    s = max(s, eps);
                    thr = sqrt( s * chi2inv_local(rmdAlpha, uu) );
                    RMD_thr(idxAll) = thr;
                    RMD_p(idxAll) = gammainc(d2_all./(2*s),uu/2,'upper');
                elseif isfinite(pooledScale)
                    s = max(pooledScale, eps);
                    thr = sqrt( s * chi2inv_local(rmdAlpha, uu) );
                    RMD_thr(idxAll) = thr;
                    RMD_p(idxAll) = gammainc(d2_all./(2*s),uu/2,'upper');
                else
                    thr = sqrt(chi2inv_local(rmdAlpha, uu));
                    RMD_thr(idxAll) = thr;
                    RMD_p(idxAll) = gammainc(d2_all/2,uu/2,'upper');
                end
            end
        end
    end

    isRMDAlphaOutlier = isfinite(RMD) & isfinite(RMD_thr) & (RMD > RMD_thr);

    isRMDOutlierFDR = false(nG,1);
    if ~isempty(rmdFDRq)
        idxP = isfinite(RMD_p);
        if any(idxP)
            [sigFDR, ~] = bhFDR(RMD_p(idxP), rmdFDRq);
            tmp = false(nG,1);
            tmp(idxP) = sigFDR;
            isRMDOutlierFDR = tmp;
        end
    end

    flagByInvalid   = (validVarRatio_zMAD < minValidVarRatio);
    flagByRatio     = (outlierRatio >= subjOutlierRatioThr);
    flagByRMD       = isRMDAlphaOutlier | isRMDOutlierFDR;

    infoLowRMDDims     = (m_i < 2);
    flagByLowRMDDims = false(nG,1);

    flagCandidate = flagByInvalid | flagByRatio | flagByRMD | flagByLowRMDDims;

    capN        = floor(groupFlagCapRatio * nG);
    flagFinal = false(nG,1);

    forceIdx = find(flagByInvalid);
    if ~isempty(forceIdx), flagFinal(forceIdx) = true; end

    residualCand = setdiff(find(flagCandidate), forceIdx);
    capResidual  = max(0, capN - numel(forceIdx));

    if ~isempty(residualCand) && capResidual > 0
        marginRMD = zeros(numel(residualCand), 1);
        isRMDcand = flagByRMD(residualCand) & isfinite(RMD(residualCand)) & isfinite(RMD_thr(residualCand));
        marginRMD(isRMDcand) = max(0, (RMD(residualCand(isRMDcand)) - RMD_thr(residualCand(isRMDcand))) ./ ...
            max(RMD_thr(residualCand(isRMDcand)), eps));
        candTbl = table(residualCand(:), outlierRatio(residualCand), ...
                        meanAbsZMAD(residualCand), marginRMD, ...
                        'VariableNames', {'RowIdx','OutlierRatio','MeanAbsZMAD','MarginRMD'});
        candTbl = sortrows(candTbl, {'MarginRMD','OutlierRatio','MeanAbsZMAD','RowIdx'}, ...
                           {'descend','descend','descend','ascend'}, 'MissingPlacement','last');
        pick = candTbl.RowIdx(1:min(capResidual, height(candTbl)));
        flagFinal(pick) = true;
    end

    PrimaryReason = strings(nG,1);
    for ii = 1:nG
        if flagFinal(ii)
            if flagByInvalid(ii)
                PrimaryReason(ii) = "FlagByInvalid";
            elseif flagByRMD(ii)
                PrimaryReason(ii) = "HighRMD";
            elseif flagByRatio(ii)
                PrimaryReason(ii) = "HighOutlierRatio";
            elseif flagByLowRMDDims(ii)
                PrimaryReason(ii) = "LowRMDDims";
            else
                PrimaryReason(ii) = "FlaggedByRanking";
            end
        else
            if flagCandidate(ii), PrimaryReason(ii) = "CandidateNotFlagged"; end
        end
    end

    summary = table;
    summary.(idVar)            = T.(idVar)(idxG);
    summary.GroupLabel         = repmat(grpLabelThis, nG, 1);
    summary.GroupNum           = repmat(gval, nG, 1);
    summary.OutlierVars        = outlierCount;
    summary.TotalVars          = totalVarsValid;
    summary.ValidVarRatio      = validVarRatio_zMAD;
    summary.ValidVarRatio_RMD  = ternary(pvc==0, nan(nG,1), validVarRatio_RMD);
    summary.OutlierRatio       = outlierRatio;
    summary.MeanAbsZMAD        = meanAbsZMAD;
    summary.RMD                = RMD;
    summary.RMD_Thr            = RMD_thr;
    summary.RMD_DoF            = m_i;
    summary.RMD_p              = RMD_p;
    summary.IsRMDOutlier       = isRMDAlphaOutlier;
    summary.IsRMDOutlier_FDR   = isRMDOutlierFDR;
    summary.FlagByInvalid    = flagByInvalid;
    summary.FlagByRatio      = flagByRatio;
    summary.FlagByRMD        = flagByRMD;
    summary.FlagByLowRMDDims = flagByLowRMDDims;
    summary.Info_LowRMDDims    = infoLowRMDDims;
    summary.Info_LowInfoGroup  = false(nG,1);
    summary.FlagCandidate    = flagCandidate;
    summary.Flagged        = flagFinal;
    summary.PrimaryReason      = PrimaryReason;
    summary.CapN               = repmat(capN, nG, 1);
    if capN==0
        summary.CapNote = repmat("Group cap=0 (n<20). Policy 5% prevents flags except invalids (forced).", nG,1);
    else
        summary.CapNote = repmat("", nG,1);
    end
    summary.pEff               = repmat(pEff, nG, 1);
    summary.pvc                = repmat(pvc,  nG, 1);

    summaryByGroup{g} = summary;

    flaggedRows = summary(flagFinal, :);
    if ~isempty(flaggedRows)
        if isempty(flaggedRowsAll)
            flaggedRowsAll = flaggedRows;
        else
            flaggedRowsAll = [flaggedRowsAll; flaggedRows];
        end
    end

    varDiag.IncludedInRMD = false(numel(varNames),1);
    if pvc>0, varDiag.IncludedInRMD(validColsR(:)) = true; end
    writeVarDiagnostics(reportFile, grpLabelThis, gval, varDiag);

    NumCandidates = sum(flagCandidate);
    NumFlagged    = sum(flagFinal);
    NumForced     = numel(forceIdx);
    NumCapped     = max(0, NumCandidates - NumFlagged);
    rmdThrSummary = median(RMD_thr, 'omitnan');
    auditRows = [auditRows; table(grpLabelThis, gval, nG, pEff, minEffVars, ...
        NumCandidates, capN, NumFlagged, NumForced, NumCapped, pvc, rmdThrSummary, ...
        'VariableNames', {'GroupLabel','GroupNum','N','pEff','MinEffVars','NumCandidates','CapN','NumFlagged','NumForced','NumCapped','pvc','RMD_ThrSummary'})];

    fprintf('Group %s: n=%d, candidates=%d (forced=%d), flagged=%d (cap %d, capped=%d)\n', ...
        string(grpLabelThis), nG, NumCandidates, NumForced, NumFlagged, capN, NumCapped);
end

for g = 1:numel(grpVals)
    gval = grpVals(g);
    if ~isempty(summaryByGroup{g})
        rawLabel  = char(groupMap.GroupLabel(groupMap.GroupNum==gval));
        sheetBase = ['Group_' rawLabel '_' num2str(gval) '_Summary'];
        sheetNameSafe = safeSheetName(sheetBase);
        try
            writetable(summaryByGroup{g}, reportFile, 'Sheet', sheetNameSafe, 'WriteMode','overwritesheet');
        catch
            writetable(summaryByGroup{g}, reportFile, 'Sheet', sheetNameSafe);
        end
    end
end

if exist('flaggedRowsAll','var') && ~isempty(flaggedRowsAll)
    try
        writetable(flaggedRowsAll, reportFile, 'Sheet', 'Flagged', 'WriteMode','overwritesheet');
    catch
        writetable(flaggedRowsAll, reportFile, 'Sheet', 'Flagged');
    end
else
    if any(~cellfun(@isempty, summaryByGroup))
        ref = summaryByGroup{find(~cellfun(@isempty,summaryByGroup),1)};
        emptyFlagged = ref([],:);
    else
        emptyFlagged = table;
    end
    try
        writetable(emptyFlagged, reportFile, 'Sheet', 'Flagged', 'WriteMode','overwritesheet');
    catch
        writetable(emptyFlagged, reportFile, 'Sheet', 'Flagged');
    end
end

if ~isempty(auditRows)
    try
        writetable(auditRows, reportFile, 'Sheet', 'CapAudit', 'WriteMode','overwritesheet');
    catch
        writetable(auditRows, reportFile, 'Sheet', 'CapAudit');
    end
end

paramsTbl = table();
paramsTbl = addParam(paramsTbl, 'zMAD threshold',                               num2str(zmadThresh));
paramsTbl = addParam(paramsTbl, 'Subject outlier ratio threshold',              num2str(subjOutlierRatioThr));
paramsTbl = addParam(paramsTbl, 'Group flagging cap (ratio)',                    num2str(groupFlagCapRatio));
paramsTbl = addParam(paramsTbl, 'Min valid variable ratio',                     num2str(minValidVarRatio));
paramsTbl = addParam(paramsTbl, 'MAD floor (fraction of median MAD)',           num2str(madFloorFracOfMedian));
paramsTbl = addParam(paramsTbl, 'Near-constant MAD fraction of median',         num2str(nearConstFracOfMed));
paramsTbl = addParam(paramsTbl, 'MinEffVarsAbs',                                num2str(minEffVarsAbs));
paramsTbl = addParam(paramsTbl, 'MinEffVarsFrac',                               num2str(minEffVarsFrac));
paramsTbl = addParam(paramsTbl, 'Derived min effective variables',              num2str(minEffVars));
paramsTbl = addParam(paramsTbl, 'RMD min obs per variable',                     num2str(rmdMinObsPerVar));
paramsTbl = addParam(paramsTbl, 'RMD alpha (upper quantile)',                   num2str(rmdAlpha));
paramsTbl = addParam(paramsTbl, 'RMD regularization (lambda0 factor)',          num2str(rmdLambda0Factor));
paramsTbl = addParam(paramsTbl, 'RMD max reg iterations',                       num2str(rmdMaxRegIter));
paramsTbl = addParam(paramsTbl, 'InlierCovMinBase',                             num2str(rmdInlierMinBase));
paramsTbl = addParam(paramsTbl, 'RMD thresholding',                             'Subject-specific DoF; chi-square with median-matching; unit-scale fallback');
paramsTbl = addParam(paramsTbl, 'Covariance strategy',                          'Pairwise-NaN covariance; pair-count-aware correlation shrinkage + nearest-SPD + ridge');
paramsTbl = addParam(paramsTbl, 'Low-information policy',                       sprintf('No flags when pEff < max(%d, ceil(%.2f * p)).', minEffVarsAbs, minEffVarsFrac));
paramsTbl = addParam(paramsTbl, 'zMAD scaling constant (Phi^-1(0.75))',         '0.674489750196082');
paramsTbl = addParam(paramsTbl, 'Total analysis variables (p)',                 num2str(pTotal));
paramsTbl = addParam(paramsTbl, 'RMD min pairs for correlation',                num2str(rmdMinPairsForCorr));
paramsTbl = addParam(paramsTbl, 'RMD global correlation quantile',              num2str(rmdGlobalCorrQuantile));
paramsTbl = addParam(paramsTbl, 'RMD max |correlation| cap',                    num2str(rmdMaxAbsCorr));
paramsTbl = addParam(paramsTbl, 'Nearest-SPD eigenvalue floor',                 num2str(rmdNearestSPD_EpsEig));
paramsTbl = addParam(paramsTbl, 'Nearest-SPD max iterations',                   num2str(rmdNearestSPD_MaxIter));
paramsTbl = addParam(paramsTbl, 'Sheet',                                        mat2str(sheetName));
paramsTbl = addParam(paramsTbl, 'Source file',                                  filePath);
utcNow  = char(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd HH:mm:ss Z'));
paramsTbl  = addParam(paramsTbl, 'Run datetime (UTC)',                          utcNow);

envMeta = getEnvironmentMeta();
paramsTbl  = addParam(paramsTbl, 'MATLAB version',                              envMeta.MatlabVersion);
paramsTbl  = addParam(paramsTbl, 'MATLAB release',                              envMeta.MatlabRelease);
paramsTbl  = addParam(paramsTbl, 'Toolboxes (names)',                           strjoin(envMeta.ToolboxNames, ', '));
paramsTbl  = addParam(paramsTbl, 'Machine/arch',                                envMeta.Machine);
paramsTbl  = addParam(paramsTbl, 'Report file path',                            reportFile);

try
    writetable(paramsTbl, reportFile, 'Sheet', 'Parameters', 'WriteMode','overwritesheet');
    writetable(groupMap, reportFile, 'Sheet', 'GroupMap', 'WriteMode','overwritesheet');
catch
    writetable(paramsTbl, reportFile, 'Sheet', 'Parameters');
    writetable(groupMap, reportFile, 'Sheet', 'GroupMap');
end

fprintf('\nQC completed. Group-wise report: %s\n',reportFile);
end

function x = coerceColumnToDouble(col)
    if isnumeric(col)
        x = double(col);
    elseif islogical(col)
        x = double(col);
    elseif iscell(col)
        x = nan(size(col));
        numMask = cellfun(@(v) isnumeric(v)&&isscalar(v)&&isfinite(v), col);
        if any(numMask)
            x(numMask) = cellfun(@double, col(numMask));
        end
        strMask = cellfun(@(v) ischar(v)||isstring(v), col);
        if any(strMask)
            s = normalizeNumberStrings(string(col(strMask)));
            x(strMask) = str2double(s);
        end
    elseif isstring(col) || ischar(col) || iscategorical(col)
        s = normalizeNumberStrings(string(col));
        x = str2double(s);
    elseif isdatetime(col) || isduration(col)
        x = NaN(size(col));
    else
        error('Unsupported variable type: %s', class(col));
    end
end

function sOut = normalizeNumberStrings(sIn)
    s = strtrim(string(sIn));
    s = replace(s, " ", ""); s = replace(s, "'", "");
    sOut = s;
    for k = 1:numel(s)
        t = s(k);
        if strlength(t)==0, sOut(k)=t; continue; end
        hasDot = contains(t,"."); hasCom = contains(t,",");
        if hasDot && hasCom
            tc = char(t);
            posDot = find(tc=='.',1,'last'); posCom = find(tc==',',1,'last');
            if posDot > posCom
                t = replace(t, ",", "");
            else
                t = replace(t, ".", "");
                t = replace(t, ",", ".");
            end
        elseif ~hasDot && hasCom
            t = replace(t, ",", ".");
        end
        sOut(k) = t;
    end
end

function [C, Npairs] = pairwiseNanCovSample(Z)
    [~, p] = size(Z);
    C = NaN(p,p); Npairs = zeros(p,p);
    for i=1:p
        zi = Z(:,i);
        idx_i = isfinite(zi);
        Npairs(i,i) = sum(idx_i);
        for j=i:p
            zj = Z(:,j);
            idx = idx_i & isfinite(zj);
            nij = sum(idx);
            Npairs(i,j) = nij; Npairs(j,i) = nij;
            if nij <= 1
                Cij = NaN;
            else
                xi = zi(idx); xj = zj(idx);
                mi = mean(xi); mj = mean(xj);
                Cij = ((xi-mi)'*(xj-mj)) / (nij-1);
            end
            C(i,j)=Cij; C(j,i)=Cij;
        end
    end
    d=diag(C); pos=isfinite(d)&(d>0);
    if ~any(pos), C(1:p+1:end) = 1; end
end

% Pair-count-aware correlation shrinkage toward a global quantile target followed by
% nearest-SPD correlation projection and Cholesky-verified ridge regularization.
function Creg = sanitizeCovarianceForRMD(Craw, Npairs, lambda0Factor, maxIter, ...
    minPairsForCorr, globalCorrQuantile, maxAbsCorr, epsEig, maxSPDIter)
    p = size(Craw,1);
    d = diag(Craw);
    pos = isfinite(d) & (d>0);
    if any(pos)
        med = median(d(pos), 'omitnan');
        if ~isfinite(med) || med<=0, med=1; end
        d(~pos) = med;
    else
        d(:) = 1;
    end
    s = sqrt(d); s(~isfinite(s) | s<=0) = 1;
    R = NaN(p,p);
    for i=1:p
        R(i,i) = 1;
        for j=i+1:p
            cij = Craw(i,j);
            if isfinite(cij) && isfinite(s(i)) && isfinite(s(j)) && s(i)>0 && s(j)>0
                rij = cij / (s(i)*s(j));
                R(i,j) = rij; R(j,i) = rij;
            end
        end
    end
    offMask = ~eye(p);
    rVals = R(offMask & isfinite(R));
    if isempty(rVals)
        r0 = 0;
    else
        r0 = empiricalQuantile(rVals(:), globalCorrQuantile);
    end
    r0 = max(min(r0, maxAbsCorr), -maxAbsCorr);
    for i=1:p
        for j=i+1:p
            nij = Npairs(i,j);
            rij = R(i,j);
            if ~isfinite(rij)
                rij_new = r0;
            elseif nij < max(2, minPairsForCorr)
                alpha = (minPairsForCorr - nij) / max(1, (minPairsForCorr - 1));
                alpha = max(0, min(1, alpha));
                rij_new = (1-alpha)*rij + alpha*r0;
            else
                rij_new = rij;
            end
            rij_new = max(min(rij_new, maxAbsCorr), -maxAbsCorr);
            R(i,j) = rij_new; R(j,i) = rij_new;
        end
    end
    R = (R + R')/2;
    R(1:p+1:end) = 1;
    Rsp = nearestSPDCorrelation(R, epsEig, maxSPDIter);
    D = diag(s);
    C = D * Rsp * D;
    C = (C + C')/2;
    avgVar = mean(diag(C),'omitnan'); if ~isfinite(avgVar) || avgVar<=0, avgVar=1; end
    numOff = p*(p-1);
    fracLowInfo = sum((Npairs < max(2, minPairsForCorr)) & offMask, 'all') / max(numOff,1);
    lambda = lambda0Factor * avgVar * (1 + 9*fracLowInfo);
    if ~isfinite(lambda) || lambda<=0, lambda = 1e-3 * avgVar; end
    for kk=1:maxIter
        Ctry = C + lambda*eye(p);
        Ctry = (Ctry + Ctry')/2;
        [~, pf] = chol(Ctry);
        if pf==0
            Creg = Ctry; return;
        else
            lambda = lambda * 10;
        end
    end
    dC = diag(C); dC(~isfinite(dC)|dC<=0) = max(mean(dC(isfinite(dC)&dC>0),'omitnan'), 1);
    Creg = diag(max(dC, eps));
end

function Rsp = nearestSPDCorrelation(R, epsEig, maxSPDIter)
    p = size(R,1);
    Rsp = (R + R')/2;
    Rsp(1:p+1:end) = 1;
    for it=1:max(1, maxSPDIter)
        [V, D] = eig((Rsp + Rsp')/2);
        d = diag(D);
        d(d < epsEig) = epsEig;
        Rsp = V * diag(d) * V';
        Rsp = (Rsp + Rsp')/2;
        s = sqrt(diag(Rsp)); s(~isfinite(s) | s<=0) = 1;
        S = diag(1 ./ s);
        Rsp = S * Rsp * S;
        Rsp = (Rsp + Rsp')/2;
        Rsp(1:p+1:end) = 1;
        [~, pf] = chol(Rsp);
        if pf==0, break; end
    end
end

function sheetNameSafe = safeSheetName(sheetBase)
    sheetNameSafe = regexprep(sheetBase, '[:\\\/\?\*\[\]]', '_');
    if numel(sheetNameSafe)>31, sheetNameSafe = sheetNameSafe(1:31); end
    if isempty(sheetNameSafe), sheetNameSafe = 'Sheet'; end
end

function writeVarDiagnostics(reportFile, grpLabel, gnum, varDiag)
    sheetBase = sprintf('VarDiag_%s_%d', char(grpLabel), gnum);
    sheetNameSafe = safeSheetName(sheetBase);
    try
        writetable(varDiag, reportFile, 'Sheet', sheetNameSafe, 'WriteMode','overwritesheet');
    catch
        writetable(varDiag, reportFile, 'Sheet', sheetNameSafe);
    end
end

function params = addParam(params, key, val)
    sval = string(val);
    if isempty(params)
        params = table(string(key), sval, 'VariableNames', {'Parameter','Value'});
    else
        params = [params; table(string(key), sval, 'VariableNames', {'Parameter','Value'})];
    end
end

function meta = getEnvironmentMeta()
    v = ver;
    meta.MatlabVersion = version;
    meta.MatlabRelease = version('-release');
    meta.ToolboxNames  = {v.Name};
    meta.Machine = computer;
end

function q = chi2inv_local(p,k)
    q = 2*gammaincinv(p,k/2,'lower');
end

function q = empiricalQuantile(x, alpha)
    x = x(:); x = x(isfinite(x));
    if isempty(x), q=NaN; return; end
    if alpha<=0, q=min(x); return; end
    if alpha>=1, q=max(x); return; end
    x = sort(x);
    n = numel(x);
    h = (n - 1) * alpha + 1;
    hf = floor(h); frac = h - hf;
    if hf < 1
        q = x(1);
    elseif hf >= n
        q = x(n);
    else
        q = (1 - frac) * x(hf) + frac * x(hf + 1);
    end
end

function [sig, pcrit] = bhFDR(pvals, q)
    p = pvals(:); n=numel(p);
    [ps, idx] = sort(p);
    ranks = (1:n)'; thresh = (ranks/n)*q;
    pass = ps <= thresh;
    if any(pass)
        kmax = find(pass,1,'last'); pcrit = ps(kmax);
        sigSorted = ps <= pcrit;
    else
        pcrit = 0;
        sigSorted = false(size(ps));
    end
    sig = false(n,1); sig(idx) = sigSorted;
end

function y = ternary(cond,a,b)
    if cond, y=a; else, y=b; end
end
