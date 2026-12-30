// SPDX-License-Identifier: MIT
// submark — command-line front-end.

#include <submark/hybrid.hpp>
#ifdef SUBMARK_HAS_GLB
#include <submark/glb_patcher.hpp>
#endif

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::span<const std::byte> as_bytes(const std::string& s) noexcept {
    return {reinterpret_cast<const std::byte*>(s.data()), s.size()};
}

std::string read_registry_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Unable to open registry file: " << path << "\n";
        std::exit(2);
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct RegistryStorage {
    std::vector<std::string> authors;
    std::vector<std::string> keys;
    std::vector<submark::KeyEntry> entries;
};

RegistryStorage parse_registry(const std::filesystem::path& path) {
    const std::string content = read_registry_file(path);
    RegistryStorage store;
    size_t pos = 0;
    while (pos < content.size()) {
        size_t eol = content.find('\n', pos);
        std::string line = (eol == std::string::npos) ? content.substr(pos) : content.substr(pos, eol - pos);
        pos = (eol == std::string::npos) ? content.size() : eol + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t sep = line.find(':');
        if (sep == std::string::npos) {
            std::cerr << "Invalid registry line (expected author:key): " << line << "\n";
            std::exit(2);
        }
        store.authors.push_back(line.substr(0, sep));
        store.keys.push_back(line.substr(sep + 1));
    }
    if (store.authors.empty()) {
        std::cerr << "Registry file is empty: " << path << "\n";
        std::exit(2);
    }
    store.entries.reserve(store.authors.size());
    for (size_t i = 0; i < store.authors.size(); ++i) {
        store.entries.push_back({store.authors[i], as_bytes(store.keys[i])});
    }
    return store;
}

std::string resolve_key(std::string_view env_var) {
    const char* val = std::getenv(std::string(env_var).c_str());
    if (!val || *val == '\0') {
        std::cerr << "Missing or empty key in environment variable: " << env_var << "\n";
        std::exit(2);
    }
    return std::string(val);
}

void print_usage() {
    std::cerr << "Usage:\n"
              << " submark embed <in.glb> <out.glb> [--key-env VAR] [--radial-only] [--no-clamp]\n"
              << " submark detect <in.glb> [--key-env VAR] [--radial-only] [--alpha 1e-4]\n"
              << " submark identify <in.glb> <registry.txt> [--radial-only] [--alpha 1e-4]\n"
              << "\n"
              << "Default key env var: SUBMARK_KEY\n"
              << "Registry format: one 'author_id:secret_key' per line ('#' comments allowed).\n";
}

void print_matches(const submark::GlbDetectReport& report) {
    for (const auto& m : report.meshes) {
        std::cout << "mesh[" << m.mesh_index << "] " << (m.mesh_name.empty() ? "<unnamed>" : m.mesh_name)
                  << " (unique_verts=" << m.unique_vertices << ", status=" << submark::to_string(m.status) << ")\n";
        if (m.status != submark::Status::Ok) continue;
        for (const auto& match : m.matches) {
            std::cout << " " << (match.matched ? "MATCH " : "     ") << std::setw(18) << std::left << match.author_id
                      << " p=" << std::scientific << std::setprecision(2) << match.score.p_value
                      << " radial_t=" << std::fixed << std::setprecision(2) << match.score.radial_t
                      << " spectral_z=" << match.score.spectral_z << "\n";
        }
    }
    for (const auto& a : report.animations) {
        std::cout << "anim[" << a.animation_index << "] " << (a.animation_name.empty() ? "<unnamed>" : a.animation_name)
                  << " (tracks=" << a.evaluated_tracks << ", status=" << submark::to_string(a.status) << ")\n";
        if (a.status != submark::Status::Ok) continue;
        for (const auto& match : a.matches) {
            std::cout << " " << (match.matched ? "MATCH " : "     ") << std::setw(18) << std::left << match.author_id
                      << " p=" << std::scientific << std::setprecision(2) << match.p_value << " z=" << match.z_score
                      << " pairs=" << match.active_pairs << "\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage();
        return 1;
    }
    const std::string_view cmd = argv[1];
    std::string key_env = "SUBMARK_KEY";
    double family_alpha = 1e-4;
    bool radial_only = false;
    bool clamp_bounds = true;
    std::vector<std::string> positional;
    for (int i = 2; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--key-env" && i + 1 < argc) {
            key_env = argv[++i];
        } else if (arg == "--alpha" && i + 1 < argc) {
            family_alpha = std::strtod(argv[++i], nullptr);
        } else if (arg == "--radial-only") {
            radial_only = true;
        } else if (arg == "--no-clamp") {
            clamp_bounds = false;
        } else if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else {
            positional.emplace_back(arg);
        }
    }

#ifndef SUBMARK_HAS_GLB
    std::cerr << "Built without SUBMARK_BUILD_GLB=ON; CLI requires GLB support.\n";
    return 2;
#else
    submark::HybridConfig hcfg{};
    hcfg.enable_spectral = !radial_only;

    if (cmd == "embed") {
        if (positional.size() != 2) {
            print_usage();
            return 1;
        }
        const std::string key = resolve_key(key_env);
        submark::GlbPatchOptions opts{};
        opts.watermark = hcfg;
        opts.clamp_to_accessor_bounds = clamp_bounds;
        auto res = submark::embed_glb_file(positional[0], positional[1], as_bytes(key), opts);
        if (!res.ok()) {
            std::cerr << "embed failed: " << submark::to_string(res.status) << "\n";
            return 1;
        }
        std::cout << "Patched " << res.value.patched_mesh_count << " / " << res.value.meshes.size() << " meshes"
                  << ", " << res.value.patched_track_count << " animation tracks"
                  << " -> " << positional[1] << "\n";
        for (const auto& m : res.value.meshes) {
            std::cout << " mesh[" << m.mesh_index << "] " << (m.mesh_name.empty() ? "<unnamed>" : m.mesh_name)
                      << " status=" << submark::to_string(m.status) << " rms=" << std::scientific
                      << std::setprecision(2) << m.stats.rms_displacement_rel << " clamped=" << m.clamped_vertices
                      << "\n";
        }
        for (const auto& a : res.value.animations) {
            std::cout << " anim[" << a.animation_index << "] "
                      << (a.animation_name.empty() ? "<unnamed>" : a.animation_name) << " patched=" << a.patched_tracks
                      << " skipped=" << a.skipped_tracks << "\n";
        }
        return 0;
    }

    if (cmd == "detect") {
        if (positional.size() != 1) {
            print_usage();
            return 1;
        }
        const std::string key = resolve_key(key_env);
        const std::array<submark::KeyEntry, 1> registry{{{"self", as_bytes(key)}}};
        auto res = submark::identify_glb_file(positional[0], registry, hcfg, family_alpha);
        if (!res.ok()) {
            std::cerr << "detect failed: " << submark::to_string(res.status) << "\n";
            return 1;
        }
        print_matches(res.value);
        return 0;
    }

    if (cmd == "identify") {
        if (positional.size() != 2) {
            print_usage();
            return 1;
        }
        RegistryStorage store = parse_registry(positional[1]);
        auto res = submark::identify_glb_file(positional[0], store.entries, hcfg, family_alpha);
        if (!res.ok()) {
            std::cerr << "identify failed: " << submark::to_string(res.status) << "\n";
            return 1;
        }
        print_matches(res.value);
        return 0;
    }

    print_usage();
    return 1;
#endif
}