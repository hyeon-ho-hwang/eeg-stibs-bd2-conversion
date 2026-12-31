function assemble_stibs_features()
% Match the private participant register to the 60-s analyses by basename.
% Group codes are 0 for stable MDD, 1 for converted BD II and 2 for controls.
root = fullfile('data','features');
input = fullfile(root,'participants.xlsx');
opts = detectImportOptions(input,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
T = readtable(input,opts);
T.ID = strtrim(T.ID);
assert(all(~ismissing(T.ID) & strlength(T.ID)>0) && height(T)==numel(unique(lower(T.ID))), ...
    'Participant codes must be unique and nonempty.');
assert(isnumeric(T.Group) && all(ismember(T.Group,[0 1 2])), 'Use numeric groups 0, 1 or 2.');
clinical = {'BDI_II','STAI_S','STAI_T'};
if ~all(ismember(clinical,T.Properties.VariableNames)), clinical = {}; end
T = T(:,[{'ID','Group'},clinical]);

selected = fullfile('data','clean60s_set');
S = load(fullfile(selected,'STIBS_STNRI_EffZ_2Donly_seqMC_clean.mat'),'results','selectionIndex');
assert(isfield(S,'selectionIndex') && isequal(S.selectionIndex,stibs_selection_index(selected)), ...
    'STIBS:StaleAnalysis','The analysis does not match the selected recordings. Repeat selection and analysis in a fresh directory.');
keys = string({S.results.SubjectID});
assert(numel(unique(lower(keys)))==numel(keys), 'Duplicate analysis basename.');
[ok,index] = ismember(lower(T.ID + "_clean60s.set"),lower(keys));
assert(all(ok), 'At least one registered participant has no matching successful analysis.');
pairs = nchoosek(1:9,2);
matrixIdx = sub2ind([9 9],pairs(:,1),pairs(:,2));
names = ["GlobalSTNRI","braSTNRI_values_" + (1:9), ...
    ("braSTIBS_matrix_" + pairs(:,1) + "_" + pairs(:,2)).'];
for m = 4:8
    key = sprintf('m%d',m);
    ready = arrayfun(@(i) isfield(S.results(i).Analysis,key),index);
    if ~all(ready)
        assert(m>4, 'At least one registered participant lacks the primary word length.');
        warning('Omitting m=%d because at least one participant lacks this word length.',m);
        continue;
    end
    X = nan(height(T),46);
    for i = 1:height(T)
        a = S.results(index(i)).Analysis.(key);
        M = a.braSTIBS_matrix;
        assert(isequal(size(M),[9 9]) && issymmetric(M) && all(diag(M)==0), ...
            'Invalid braSTIBS matrix.');
        X(i,:) = [a.GlobalSTNRI, a.braSTNRI_values(:).', M(matrixIdx).'];
    end
    assert(all(isfinite(X) & X>=0 & X<=1,'all'), 'Invalid STIBS distance.');
    A = [T, array2table(X,'VariableNames',cellstr(names))];
    filename = sprintf('stibs_features_m%d.xlsx',m);
    if m == 4, filename = 'stibs_features.xlsx'; end
    fullFile = fullfile(root,filename);
    mlFile = fullfile(root,sprintf('stibs_ml_m%d.xlsx',m));
    assert(~isfile(fullFile) && ~isfile(mlFile),'Archive previous tables before assembly.');
    writetable(A,fullFile);
    writetable(A(A.Group~=2,["ID","Group",names]),mlFile);
end
end
