#!/bin/bash
set -eu
: "${POOL_STATE:?Path used by replica_pool.sh required}"
for item in proxy epp a b host; do
    if test -s "$POOL_STATE/$item.id"; then
        cid=$(cat "$POOL_STATE/$item.id")
        test "$cid" = "$(docker inspect --format '{{.Id}}' pool9-"$item")"
        docker stop -t 12 "$cid"
        docker rm -v "$cid"
    fi
done
