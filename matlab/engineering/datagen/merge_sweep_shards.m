function index = merge_sweep_shards(outDir, shardCount)
%MERGE_SWEEP_SHARDS Deterministically merge crash-safe parallel indexes.
arguments
    outDir (1,1) string
    shardCount (1,1) double {mustBeInteger,mustBePositive}
end
parts = cell(shardCount, 1);
for shard = 1:shardCount
    path = fullfile(outDir, sprintf('index_shard_%02d_of_%02d.csv', ...
        shard, shardCount));
    assert(isfile(path), 'missing shard index: %s', path);
    parts{shard} = readtable(path, 'TextType', 'string');
end
index = sortrows(vertcat(parts{:}), 'id');
assert(height(unique(index(:, 'id'), 'rows')) == height(index), ...
    'duplicate scenario ids across shard indexes');
assert(all(index.status == "ok"), 'one or more shard simulations failed');
assert(all(index.n_points == 4001), 'one or more scenarios has wrong length');
writetable(index, fullfile(outDir, 'index.csv'));
fprintf('merged %d successful scenarios -> %s\n', height(index), outDir);
end
