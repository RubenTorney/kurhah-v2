// SPDX-License-Identifier: Apache-2.0
// kurhah-inspect: fast metadata & tensor inspector for DeepSeek-V4.1-Flash-1214 GGUFs and TKEX0001 v2 sidecars.
#include <cstdio>
#include <string>
#include "../src/ds_desc.h"
#include "../src/gguf.h"
#include "../src/tarkh_expert_file.h"

using namespace kurhah;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model-00001-of-N.gguf | experts.tkex>\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    try {
        if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".tkex") == 0) {
            tarkh::TarkhExpertFile tf;
            tf.open(path, 40, 384, 5120, 2304);
            std::printf("TKEX0001 v%u | layers=%lld experts=%lld embd=%lld ff=%lld | shards=%zu | rot_block=%u | total=%.2f GiB\n",
                        tf.version(), (long long)tf.n_layer(), (long long)tf.n_expert(),
                        (long long)tf.n_embd(), (long long)tf.n_ff(), tf.n_shards(),
                        tf.rot_block(), (double)tf.total_bytes() / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }
        Gguf g(path, true);
        std::printf("GGUF shards=%zu | arch=%s | tensors=%zu\n", g.n_shards(), g.arch().c_str(), g.tensors().size());
        if (g.arch() == "deepseek41") {
            DsDesc d = DsDesc::from(g);
            std::printf("DeepSeek-V4.1-Flash | layers=%lld embd=%lld heads=%lld/%lld experts=%lld top-%lld ff_exp=%lld vocab=%lld\n",
                        (long long)d.n_layers, (long long)d.n_embd, (long long)d.n_head, (long long)d.head_dim,
                        (long long)d.n_expert, (long long)d.k, (long long)d.n_ff_exp, (long long)d.n_vocab);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "kurhah-inspect error: %s\n", e.what());
        return 1;
    }
}
