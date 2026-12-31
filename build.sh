#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=525dba5653262812d0a607e9ef1d81a9c74a2fee
mkdir -p build
base="$PWD/build/upstream"
fast="$PWD/build/patched"
if [[ ! -d "$base/.git" ]]; then
    git init -q "$base"
fi
if ! git -C "$base" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$base" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
fi
git -C "$base" checkout --detach "$rev"
git -C "$base" diff --quiet HEAD || { echo 'Baseline source is modified' >&2; exit 1; }
if [[ ! -e "$fast/.git" ]]; then
    git -C "$base" worktree add --detach "$fast" "$rev"
fi
test "$(git -C "$fast" rev-parse HEAD)" = "$rev"
# Upgrade the original generated worktree only if its diff is known verbatim.
old=$(git -C "$fast" diff HEAD | git hash-object --stdin)
if [[ $old == 2c59e817472554bdfc1dd592c3c411ce9209916f ||
      $old == ca7d0d560e9c8d647f75b96736b8088adff13190 ||
      $old == e236ba9a6b553cb260e11de2b35a9559a09325af ||
      $old == c7a99b8307bceab025de156dcccb0fd77f05eeed ||
      $old == 8e8f22ef6cd474744b6176b17c7d04a8760bd010 ||
      $old == 854d8fa96106762a053eae35301ad86d023f72a6 ||
      $old == 727ffa0d8710ac0f78c7365d3ce150662ee22a0b ||
      $old == 8b75b0c566ca52b2de59066c60e13910248e6aaf ||
      $old == 970fa54762b2e190bd0b1b24f2f2934093cf5b04 ||
      $old == 1dfdb56f6f73461b0b00f99b9b21c139ad3c5142 ||
      $old == 51b410d42ee0327c20c084d6f35529f773b83722 ||
      $old == 516e78c6e645a30f0c57f7158802d84883a22cd7 ||
      $old == 4b8541b6625acc922a126a54838a349364a50765 ||
      $old == 4f08e53f89efcd316976a3e5807424a501ecdbb0 ||
      $old == c0152e1bb15454958214092228f11c7daf3603a4 ||
      $old == b84a1c85164675d454b9d33193532c822f2f23f9 ||
      $old == 439e763efa01262c41cadc2d9a2dbb09203c40a2 ||
      $old == 1cc4956ad161ce24349728c6a00ea6f9c102ebcf ||
      $old == 14b73c535c2434204fd1d862470d9392fe951382 ||
      $old == a7821edca0e49b04c4229e33102898b1c8d4e781 ||
      $old == d008a22b13a294474bb69293b58ee42f603191fe ||
      $old == 2da9b08f1097973c19483b08e6ff53a1b2dc1bff ||
      $old == 0305d390f8a95af348d824d7567bb2e688d513c5 ||
      $old == a6e1626fb60c9f0ea28c438accbdb3125fecaa0f ||
      $old == 939ac4cc2b7a653dc48bb1188712db572e1fad84 ||
      $old == e05e49cef86c350b00a74174a6b23aef7c76e8f0 ||
      $old == d82eafcacea2ac1024d610dc7138916dcb8b4a0a ||
      $old == 568e9a816c71a91235a07c0a698c9c726155b8fe ||
      $old == 915827d5aa5fc60b2f1c045d9ee15941cde2c255 ||
      $old == 532308a54edce942a48127cfce9755b90737a185 ||
      $old == c9f7b277a3f30e4ea72867422c0759c130695513 ||
      $old == dada613a8bec3ac774fafebfbacbb09688e91839 ||
      $old == ba4695eac2aa65be55df4412e5c87a45bc65d43c ||
      $old == 09972d21ead8f044e7cbdeac455545c9750889fc ||
      $old == 5de54381ba7d8410c48a74c0f6056b38a81466e9 ||
      $old == df88677064f5068799ee88a646cc3191e24b3225 ||
      $old == 5aebcfd4a36177c10d375da099d93d5fa3633df9 ||
      $old == a94bedaf57beeb55d6dd6b7ae793b1b7fe1f9297 ||
      $old == 468d2a9af0d8f93df90ba6bbf36a1e33d6f8f219 ||
      $old == 0cd75a275fae7f9d5dd63a0ee2e9e1c5934ce360 ||
      $old == 5c776da0420049262dc6edd8912a0f50706683c5 ||
      $old == e6a4147f8dda1883ff600f5eaabafa0d93ae474b ||
      $old == 89e0e0f73abb0d268370ea2aa16337e4d4604887 ||
      $old == f63ff69e8771061a6c71d365c08257a76ea6e5cc ||
      $old == 59ebd84b2ece0e27181663a07c11a7773007fdd2 ||
      $old == 426226f46c3a6414827fc1df35c9c3f431b7e68e ||
      $old == ef8e1f007dae5d8465cab937900c3256c9ae9a07 ||
      $old == 43acb4983e443020b2b116c5c5437f26be650a4b ||
      $old == aef24391ce62f7dc495c090d131fcf2ff0c0ae7c ||
      $old == bbe8e55c55c3dac03dd9887be687d332788bbdb1 ||
      $old == 5b6c0431817cafe35d58bc444c2a8fa564a78865 ||
      $old == 5a0ae78809c6c678f5feced7f6a926b631c43c23 ||
      $old == 9ba827386c28beec4351bd9e867195d0318774c0 ||
      $old == e526bca1ce850eeb37240a5ba63d884995e71a52 ||
      $old == b7f618a16f07d83c32ee2c7c9dc73633cd4cabf8 || $old == 3143b9c7fe63478b9ebebd3c515b1c5be5a16f50 || $old == ac667ec18d5f5059b58bf8f8ef11e3dd73820fd5 ||
      $old == 7841582a73ae058edb717b77ae7e742a9acf4727 ||
      $old == 578b8a588fd2f86f344af2bd394a710c69a4cbae ||
      $old == 5621b27175dce6a1799de21e5a6f47d7e0014449 ||
      $old == dec3d57366b740699280805fa0629f8cd1d74b5b ||
      $old == a7348b95c1a0b9fac60ccad200ceeb74c682a3de ||
      $old == b6bbbce2d1f01f8578d1ec34d03ea4c4faab6e06 ||
      $old == 322582058aa7fb93d6d773e7df507355aa8f53b4 ||
      $old == c3645f49bfc235166e21585eec4b7e31e8b6ce81 ||
      $old == 0528727009082dc1255c5d345e5d7b2121a6913c ||
      $old == 395e370b22effccb313bda2c91b0f65f8c6d2e49 ||
      $old == 5ab1e691961aa05699342676ebcdc74247e40e95 ||
      $old == bb381c232388bb7e6df595881a30cf186d1754a5 ||
      $old == 0bd431978765436fe303936dbd0cd98c4f4efcfe ||
      $old == 3e1768c1f47224f0af84ba5f3408824cbd61ac0c ||
      $old == ff69fea806fa902b45fff07e58497ed7859f83f2 ||
      $old == 35c7a29c867cb8c06adcee9b69810baab442bd31 ||
      $old == 3cabb4d5eb6ff4c57aea611d99ed8233227f243e ||
      $old == 359f6ad0b3b813f3e647311c52071e783b31cbf3 ||
      $old == 669379e25516dd69236b4c5323341ec045a1e7f9 ||
      $old == b8bd3978fc536870db1662760d65561ffaf2b7ae ||
      $old == 8fc5defce2a8aa2856070d0f533ff144caa6e1dd ||
      $old == 7460b6fbefa5ece032dbb49c84164149cdf6f2b3 ||
      $old == ffce2ae01eaf0655c24250af304a342aae32ec87 ||
      $old == de182b7835b71e45cb42b7fbfdc9fd76decb55dc ||
      $old == 8e99056f62607b7feef9a748b76d3654a3783df4 || $old == cfe2ce2f1c150dfb2a5c83cec7ac37b44e8f335c || $old == efed43b48cda868842fd4059f0bde7dc145abb2c || $old == 77ca3c0fa76c8942d2ada37e6bc766bc96b8411f || $old == 7bddb2d8f2cc66046924a02de6e36cc841278b21 || $old == 3d177aece13f44a37baf38ce6a70e511e6f4b219 || $old == 067229c837310c8ae4713dd2817fe8d8797fbe1a || $old == cb1b6a513a17e3a5ee84760b53cd723e44e4510f || $old == 894652534ae2c65a3f561791a6f1c0e3fb0136f3 || $old == 77c82027bbd06042300faa8d28497ac33f8835bf ||
      $old == 2be6c7c1f063a89b293d6827f09f9d0aad9f9669 || $old == f791776d0034e44557e04fab91decb5193decdcc || $old == c1b712dc6a7f9ae4476e6d31db433a380b0f328d || $old == 1f8373c7ad3c8fe5602319cf408481f44c51773a || $old == e0ecdcbb7b7e1222c8da6d2c190e706e9820101f || $old == 6d71f5adfbe9689301ca584a05c205e84f716118 || $old == 38fca4e65419b2ecb07c839921a9d89498c5386f ||
      $old == 4a2c529527b110285427981d3b73ed1389f04cc2 || $old == bf87703b4d783a255d89035b17eff3b88730c6e7 || $old == 9e2fbb09aace93685e2bed005df6ed0e5332e2c2 || $old == ae4e4da1ca4cd7b816f41ea5e4ab4d48c34bf576 || $old == 1497205a1bea996cb1041210dde95135bdcd7aad || $old == c6f7ed1f123deccf8270137c648295ebdaaed1af || $old == ff95649d0525b9e40e8fded904514b5225b53ea4 || $old == db6993c0c9bb8754f25b8e0fdf15e9be366792a3 || $old == 2ae7830df38ddb363e8a916f59a42c97939bb8cb || $old == 6723f2161dc1ef7f9a8dcc66d80e684e3a9c0d40 || $old == e52a9c71ad6243b9c60edadc33fd2acc5a99356f || $old == 24cf5602a8796c43e1430230b7ab879a441191a5 || $old == 237a11aa52e9a3f1c9269ef95e50a8c81c78720c || $old == 66f384f258bbb0005fa6977f69598be1d5a63f3a || $old == 45f5073237ab076d5a70cfeab72752a3493d288e || $old == 8fb97a6792d704ed2149e9da6720437be0573020 || $old == cf8816299fc1437ef72dd0cf4353a223794a1340 || $old == b963a978e7c24fbd48089b056742265468dce0a5 || $old == 2341671d5d4c32472910195aca13847a38734967 || $old == 61f1f34b18eabbed37cd8e134eeb6112eb9ec363 || $old == 7dee3a92c0b2982e6fb0026785ccbe4c75bbd5b3 || $old == 3e530ed97ca103a67803ab263743743343e1df52 || $old == 86f330c4ec8a82e98f5645c887f8ecf22fb58563 || $old == 51f9902254f36f52baca4e6af86e6afe6de525a1 || $old == c603cb9fbc83e7b1eda2ce26cf5ecc91e2b2ea3d || $old == b2fbad6a249ad1f52d82ae37c29e61cbf6de1901 || $old == 54f3df57615ccfb4cd08f99283c2a6752daf8130 || $old == 7b5cfcfc285d5934c358951736931f8e8ad5894a || $old == 2b1dea7e8487629cf5fa2d569f66366d7715e746 || $old == c99a254d16050f37ae760f54bec74d5f26f85914 || $old == 4ac71d8f53cd652fdd4fd505e5514b1ae6a9ebd1 || $old == e1a13bbd22d8b504fbbe2bbd42927ec15cb646b5 || $old == f37dbc77c1fdf6e6f2c56c3ddaf72bf399eb5997 || $old == b65204fe11e82d6141b8e7388068ad879db959c9 || $old == a329e67ac5d848a81c65883171d551a59eb952c9 || $old == e16c68374d6d9dba8cc6fdeeb95fa817b06335e5 || $old == c3c523f066aca6d8dd566b8eb8be20c74173be9a || $old == abcaa157800e662920813d36090bdaa3c7344d29 || $old == 4258581871d233f7bc96ac78cfd9d93eb338b788 || $old == 37c98a4784bafd9b2b05d4c68f2a64dcf3881dbc || $old == 0b3c0c5649528b53f621016e1d843bd0d0c2649f || $old == 9dc24f67e725dd7926fe2af7bee0beff71acadc9 || $old == fcc5cdade8fd26489bb1f095b7edeaad4fc3fa6b || $old == 04033f828496602294a8394704e36a5d8b9bbf76 || $old == ecdaf22940c0c0ec5dd52f2c1f35285789135454 || $old == 66bf327767f5bb356d7267574e6c31cd9c33decd || $old == 1ac533432cab181ebe9628385cf0be5a2adf5241 || $old == 2717924babdd2dbfe5c92849c4d417b72605adbb || $old == 8c52c5f6007dbb9262a24e910b288e5dcc0f0752 || $old == 683bc7701634bbfc55a3ce2cb1dd5124d2a7841b || $old == 417577b3a5948dcef12dbd0f79eda2e49e762bb5 || $old == e6dfd75df52c6b60f97b6809aa4ced88150698d0 || $old == e4fb78d55725c9834e8fb3e9b9e5ba68cba3754b || $old == 1a29127b36e9b7bda0b72b916ebe115c5eebc33e || $old == eb27d22cd92f4ae62d5b689b0254d3e614c1d922 || $old == 95ce66281574836cfb20514d5a3c19079b01b068 || $old == a6e0f3c6f73c4f29fe1083882ca0c0a091df4fc1 || $old == f5e7dbdc62101b85945836408b5153420c373b11 || $old == 059963a66b2f271e048cf201b50de65974943d43 || $old == 3a13008a3dfffa0a31e2f17eac46c9e47897813e || $old == f8e434c127de3f3a2545e86c104a0424ae3e2d24 || $old == aa51dc60c54f275461014dfd44c54a4cdff91677 || $old == 1ce7fd8eca3305d4ae91608e45f4efb803db4825 || $old == 9e5a2491719620a3e6304af6752bdd910d8fe8d5 ]]; then
    git -C "$fast" diff HEAD | git -C "$fast" apply --reverse
fi
if git -C "$fast" diff --quiet HEAD; then
    git -C "$fast" apply "$PWD/ggml.patch"
fi
git -C "$fast" diff HEAD | cmp - ggml.patch
if [[ ${1:-} == --nano-graph || ${1:-} == --dense-only ]]; then
    cargo test --locked --lib
else
    cargo test --locked
fi
rustc --edition 2021 --crate-type lib -C opt-level=3 -C target-cpu=native -C panic=abort --emit=obj src/lib.rs -o build/plan.o
args=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF)
features=""
if [[ ${1:-} == --nano-graph ]]; then features="-DQROX_GRAPH_TEST"; fi
if [[ ${QROX_FUSION:-0} == 1 ]]; then features="$features -DQROX_FUSION"; fi
if [[ ${QROX_PREFETCH:-0} == 1 ]]; then features="$features -DQROX_PREFETCH"; fi
if [[ ${QROX_DECODE:-0} == 1 ]]; then features="$features -DQROX_DECODE"; fi
cmake -S "$fast" -DCMAKE_CXX_FLAGS="${CXXFLAGS:-} $features" -B build/qrox -DCMAKE_C_FLAGS="${CFLAGS:-} $features" "${args[@]}" -DQROX_DIR="$PWD" -DQROX_OBJ="$PWD/build/plan.o"
cmake --build build/qrox -j "${JOBS:-8}" --target ggml
if [[ ${1:-} == --nano-graph ]]; then
    lib="$PWD/build/qrox/bin"
    rustc --edition 2021 -O benches/nano_graph.rs -L native="$lib" -C link-arg=-Wl,-rpath,"$lib" -o build/nano-graph
    rustc --edition 2021 -O benches/nano_gdp.rs -L native="$lib" -C link-arg=-Wl,-rpath,"$lib" -o build/nano-gdp
    build/nano-gdp
    build/nano-graph "${QROX_THREADS:-4}"
    exit 0
fi
lib="$PWD/build/qrox/bin"
"${CXX:-c++}" -O3 -std=c++17 -I"$fast/ggml/include" dense.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/dense
if [[ ${1:-} == --dense-only ]]; then exit 0; fi
"${CXX:-c++}" -O3 -march=native -I"$fast/ggml/src" -std=c++17 -I"$fast/ggml/include" packed.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/packed
build/packed
"${CXX:-c++}" -O2 -std=c++17 $features -I"$fast/ggml/include" verify.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/verify
build/verify
"${CXX:-c++}" -O2 -std=c++17 -I"$fast/ggml/include" ple-native.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/ple-native
"${CXX:-c++}" -O3 -std=c++17 -I"$fast/ggml/include" head.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/head
if [[ -f /proc/cpuinfo ]] && grep -qw avx512_vnni /proc/cpuinfo; then
    QROX_PACK=1 build/verify
    dense_mode=1
else
    QROX_PACK=test-scalar build/verify
    dense_mode=test-scalar
fi
QROX_Q8=$dense_mode build/dense 3 1
QROX_Q8=$dense_mode QROX_Q8_PAIR=1 QROX_Q8_EDGES=1 build/dense 3 1
QROX_Q8=$dense_mode QROX_STREAM=1 QROX_STREAM_SMALL=1 QROX_Q8_PAIR=1 build/dense 3 2
QROX_STREAM=1 QROX_STREAM_SMALL=1 QROX_STREAM_VERIFY_ROWS=1 build/dense 7 2
cmake -S "$base" -B build/base "${args[@]}"
if [[ ${1:-} == --verify-only ]]; then
    cmake --build build/base -j "${JOBS:-8}" --target ggml
    exit 0
fi
for variant in qrox base; do
    cmake --build "build/$variant" -j "${JOBS:-8}" --target llama-batched-bench llama-completion llama-server
done
"${CXX:-c++}" -std=c++17 -I"$fast/common" -I"$fast/include" -I"$fast/ggml/include" draft-test.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama-common -lllama -lggml-cpu -o build/draft-test
build/draft-test
