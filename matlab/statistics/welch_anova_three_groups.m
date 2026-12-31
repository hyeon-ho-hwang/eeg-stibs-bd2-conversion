% welch_anova_three_groups.m
% Welch ANOVA, Benjamini-Hochberg FDR and Games-Howell post hoc comparisons.
% The optional max-statistic permutation analyses are separate sensitivity tests.
function [omni, post, clinical] = welch_anova_three_groups(wordLength, runPermutation)
if nargin < 1, wordLength = 4; end
if nargin < 2, runPermutation = false; end
validateattributes(wordLength,{'numeric'},{'scalar','integer','>=',4,'<=',8});
validateattributes(runPermutation,{'logical'},{'scalar'});
FoldName   = fullfile('data', 'features');
FileName   = 'stibs_features.xlsx';
if wordLength > 4
    FileName = sprintf('stibs_features_m%d.xlsx',wordLength);
end
inputPath  = fullfile(FoldName, FileName);

GroupOrder = [0 1 2];
Alpha      = 0.05;
Nperm      = 5000 * double(runPermutation);
AdjScope   = 'global';

oldStream = rng(20250915,'twister');
restoreStream = onCleanup(@() rng(oldStream));

fprintf('\n[1/6] Reading input table: %s\n', inputPath);
opts = detectImportOptions(inputPath,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
T = readtable(inputPath,opts);

vn = string(T.Properties.VariableNames);
gidx = find(strcmpi(vn,'Group'),1);
if isempty(gidx)
    error('Column "Group" was not found. Verify the input column headers.');
end
G = toNumericVector(T{:, gidx});
assert(isequal(unique(G(:)).', GroupOrder), 'Each of the three group codes 0, 1, 2 is required.');
assert(ismember('ID', T.Properties.VariableNames) && ~any(ismissing(T.ID)) && ...
    numel(unique(lower(strtrim(string(T.ID))))) == height(T), 'One row per unique ID is required.');

names   = string(T.Properties.VariableNames);
isEffZ  = contains(names,'EffZ','IgnoreCase',true);
isGlob  = strcmpi(names,'GlobalSTNRI');
isSTNRI = startsWith(names,'braSTNRI_values','IgnoreCase',true);
isSTIBS = startsWith(names,'braSTIBS_matrix','IgnoreCase',true);
isTarget = (isGlob | isSTNRI | isSTIBS) & ~isEffZ;

targetVars = names(isTarget);
assert(sum(isGlob)==1 && sum(isSTNRI & ~isEffZ)==9 && sum(isSTIBS & ~isEffZ)==36, ...
    'Expected one global, nine regional and 36 inter-regional EEG features.');
fprintf('[2/6] Selected target variables: %d\n', numel(targetVars));

N = height(T); V = numel(targetVars);
Y = NaN(N, V);
for j = 1:V
    col = T{:, targetVars(j)};
    Y(:,j) = toNumericVector(col);
end

assert(all(isfinite(Y),'all'), 'All 46 features must be finite for the reference analysis.');
fprintf('[3/6] Running Welch ANOVA for m=%d.\n',wordLength);
[F,t,df2,dfPair,means,counts] = welchStatistics(Y,G);
p = fcdf(F,2,df2,'upper');
omni = table(targetVars(:),repmat(2,V,1),df2(:),F(:),p(:), ...
    repmat(strjoin(string(counts),','),V,1), ...
    'VariableNames',{'Variable','df1','df2','F','p_param','Ns_str'});
pairs = nchoosek(1:3,2);
a = pairs(:,1); b = pairs(:,2);
pairLabels = string(a-1) + "-" + string(b-1);
pairLabels = repmat(pairLabels,1,V);
features = repmat(targetVars,3,1);
meanA = means(a,:); meanB = means(b,:);
nA = repmat(counts(a),1,V); nB = repmat(counts(b),1,V);
post = table(features(:),pairLabels(:),meanA(:),meanB(:),meanA(:)-meanB(:), ...
    t(:),dfPair(:),2*tcdf(abs(t(:)),dfPair(:),'upper'),nA(:),nB(:), ...
    'VariableNames',{'Variable','Pair','MeanA','MeanB','Diff','t','df','p_param','nA','nB'});

if runPermutation
    % A common permutation across all features preserves within-participant dependence.
    fMax = nan(Nperm,1);
    tMax = nan(Nperm,1);
    for i = 1:Nperm
        [fp,tp] = welchStatistics(Y,G(randperm(N)));
        fMax(i) = max(fp);
        tMax(i) = max(abs(tp),[],'all');
    end
    omni.p_perm_adj = (1 + sum(fMax >= omni.F.',1)).' / (Nperm+1);
    post.p_perm_adj = (1 + sum(tMax >= abs(post.t.'),1)).' / (Nperm+1);
    allPermutationPairs = post;
end
clinical = table();
if wordLength == 4
    [sortedP,order] = sort(omni.p_param);
    q = sortedP .* height(omni) ./ (1:height(omni))';
    omni.q_BH = nan(height(omni),1);
    omni.q_BH(order) = min(1,flipud(cummin(flipud(q))));
    significant = omni.Variable(omni.q_BH < Alpha);
    post = post(ismember(string(post.Variable),significant),:);
    post.p_GamesHowell = arrayfun(@gamesHowellThree,post.t,post.df);
    clinical = clinicalAssociations(T,G,significant);
    scope = "Primary EEG analysis. BH FDR across 46 features, then Games-Howell.";
else
    scope = "Exploratory. Unadjusted omnibus and two-sided pairwise Welch p-values.";
end

fprintf('[4/6] %s\n',scope);
outFile = fullfile(FoldName, sprintf('welch3g_m%d_%s.xlsx',wordLength, ...
    char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))));
fprintf('[5/6] Saving workbook: %s\n', outFile);
writetable(omni, outFile, 'Sheet','Omnibus');
writetable(post, outFile, 'Sheet','Posthoc');
if runPermutation
    writetable(allPermutationPairs,outFile,'Sheet','OptionalMaxT');
end
if ~isempty(clinical)
    writetable(clinical,outFile,'Sheet','ExploratoryPearson');
end
meta = table(wordLength, scope, Alpha, Nperm, string(AdjScope), ...
    'VariableNames',{'WordLength','Scope','Alpha','OptionalPermutations','PermutationScope'});
writetable(meta, outFile, 'Sheet','Meta');
fprintf('[6/6] Completed %d omnibus tests and %d pairwise contrasts.\n',height(omni),height(post));
end

function p = gamesHowellThree(t,df)
    % For three means, Q / sqrt(2) is the largest absolute projection of a
    % bivariate t onto three axes 60 degrees apart. Integrate the radial tail.
    f = @(a) exp((-df/2).*log1p((t.^2/df)./cos(a).^2));
    p = min(1, (6/pi)*integral(f,0,pi/6,'AbsTol',1e-14,'RelTol',1e-10));
end

function results = clinicalAssociations(T,G,features)
    results = table();
    scales = ["BDI_II","STAI_S","STAI_T"];
    if ~all(ismember(scales,T.Properties.VariableNames))
        fprintf('Clinical correlations omitted. BDI_II, STAI_S and STAI_T are required.\n');
        return;
    end
    for g = 0:1
        for name = features(:).'
            for scale = scales
                x = toNumericVector(T.(name));
                y = toNumericVector(T.(scale));
                keep = G == g & isfinite(x) & isfinite(y);
                x = x(keep); y = y(keep); n = numel(x);
                assert(n >= 3 && std(x) > 0 && std(y) > 0, ...
                    'Pearson correlation requires at least three nonconstant observations.');
                [r,p] = corr(x,y,'Type','Pearson','Tail','both');
                idx = randi(n,n,5000);
                xb = x(idx); yb = y(idx);
                xb = xb - mean(xb,1); yb = yb - mean(yb,1);
                rb = sum(xb.*yb,1) ./ sqrt(sum(xb.^2,1).*sum(yb.^2,1));
                valid = isfinite(rb);
                assert(any(valid), 'No valid bootstrap correlations.');
                ci = prctile(rb(valid),[2.5 97.5]);
                row = table(g,name,scale,n,r,p,ci(1),ci(2),nnz(valid), ...
                    'VariableNames',{'Group','Feature','Scale','N','r','p_uncorrected', ...
                    'PercentileLower','PercentileUpper','ValidResamples'});
                results = [results; row];
            end
        end
    end
end

function x = toNumericVector(col)
    if isnumeric(col)
        x = double(col);
    elseif islogical(col)
        x = double(col);
    else
        x = str2double(string(col));
    end
end

function [F,t,df2,dfPair,mu,n] = welchStatistics(Y,G)
    % Welch's three-group F and Satterthwaite degrees of freedom.
    mu = nan(3,size(Y,2));
    variance = mu;
    n = zeros(3,1);
    for k=1:3
        values = Y(G==(k-1),:);
        n(k) = size(values,1);
        mu(k,:) = mean(values,1);
        variance(k,:) = var(values,0,1);
    end
    assert(all(n>=2) && all(variance>0 & isfinite(variance),'all'), ...
        'Each group needs two observations and positive variance for each feature.');
    v = variance ./ n;
    w = 1 ./ v;
    rel = w ./ sum(w,1);
    center = sum(rel.*mu,1);
    A = sum((1-rel).^2 ./ (n-1),1);
    F = sum(w.*(mu-center).^2,1) ./ (2*(1+A/4));
    df2 = 8./(3*A);
    pairs = nchoosek(1:3,2);
    a = pairs(:,1); b = pairs(:,2);
    se2 = v(a,:)+v(b,:);
    t = (mu(a,:)-mu(b,:))./sqrt(se2);
    dfPair = se2.^2 ./ (v(a,:).^2./(n(a)-1) + v(b,:).^2./(n(b)-1));
    assert(all(isfinite(F)) && all(isfinite(t),'all'),'Nonfinite Welch statistics.');
end
