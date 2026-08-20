function index = upsert_stage2_index(indexPath, row)
%UPSERT_STAGE2_INDEX Atomically replace one scenario row by unique ID.
arguments
    indexPath (1,1) string
    row table
end
assert(height(row) == 1, 'stage2:Index:OneRow', ...
    'Exactly one index row is required.');
assert(ismember('id', row.Properties.VariableNames), ...
    'stage2:Index:Schema', 'Index row must contain id.');
if isfile(indexPath)
    index = readtable(indexPath, 'TextType', 'string');
    assert(isequal(index.Properties.VariableNames, row.Properties.VariableNames), ...
        'stage2:Index:Schema', 'Existing and incoming index schemas differ.');
    index(index.id == row.id, :) = [];
    index = [index; row]; %#ok<AGROW>
else
    index = row;
end
index = sortrows(index, 'id');
assert(numel(unique(index.id)) == height(index), ...
    'stage2:Index:Duplicate', 'Index must contain one row per ID.');
temp = indexPath + ".tmp." + string(char(java.util.UUID.randomUUID)) + ".csv";
guard = onCleanup(@() deleteIfExists(temp)); %#ok<NASGU>
writetable(index, temp, 'FileType', 'text');
[ok, message] = movefile(temp, indexPath, 'f');
assert(ok, 'stage2:Index:AtomicWrite', ...
    'Could not atomically replace index: %s', message);
end

function deleteIfExists(path)
if isfile(path), delete(path); end
end
