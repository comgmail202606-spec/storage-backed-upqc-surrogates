function append_stage2_final_attempt(path,status,attemptId,session,shardIndex,shardCount,message)
%APPEND_STAGE2_FINAL_ATTEMPT Append one immutable JSONL runner event.
arguments
    path (1,1) string
    status (1,1) string {mustBeMember(status,["failed","succeeded"])}
    attemptId (1,1) string
    session (1,1) double {mustBeInteger,mustBeNonnegative}
    shardIndex (1,1) double {mustBeInteger,mustBeNonnegative}
    shardCount (1,1) double {mustBeInteger,mustBePositive}
    message (1,1) string
end
assert(strlength(attemptId)>0,'stage2:Final:AttemptLog','Attempt ID is required.');
assert(shardIndex<=shardCount,'stage2:Final:AttemptLog', ...
    'Shard index must not exceed shard count.');
payload=struct('schema','stage2-final-simulation-attempt-v1', ...
    'attempt_id',char(attemptId),'session',session,'status',char(status), ...
    'shard_index',shardIndex,'shard_count',shardCount,'message',char(message), ...
    'recorded_utc',char(datetime('now','TimeZone','UTC', ...
    'Format','yyyy-MM-dd''T''HH:mm:ss.SSSXXX')));
parent=fileparts(path);if strlength(parent)>0&&~isfolder(parent),mkdir(parent);end
fid=fopen(path,'a');assert(fid>0,'stage2:Final:AttemptLog','Cannot append attempt log.');
fprintf(fid,'%s\n',jsonencode(payload));
statusCode=fclose(fid);assert(statusCode==0,'stage2:Final:AttemptLog', ...
    'Cannot durably close attempt log.');
end
