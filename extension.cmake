# SheetSage2 score transcription: the MERT-v2-FullSong encoder and the
# notation decoder, music audio to an editable ABC score.

gufo_extension_target(
  NAME gufo_sheetsage2
  SOURCES
    audio.cpp
    config.cpp
    export.cpp
    grammar.cpp
    notation.cpp
    safetensors.cpp
    tokenizer_tables.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

if(TARGET gufo_sheetsage2)
  target_include_directories(gufo_sheetsage2 PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

gufo_extension_target(
  NAME gufo_sheetsage2_hip
  SOURCES
    hip/blas.cpp
    hip/mel.cpp
    hip/runtime.cpp
    hip/weights.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_sheetsage2
    gufo_ext_runtime
    hip::host
    roc::hipblas
)

if(TARGET gufo_sheetsage2_hip)
  gufo_extension_hip_sources(gufo_sheetsage2_hip
    SOURCES
      hip/kernels.hip
  )
  target_compile_definitions(gufo_sheetsage2_hip PUBLIC ENGINE_ENABLE_HIP=1)
endif()

# gufo_ext_runtime only declares the public services; the test executables
# link the implementations themselves, the way the link contracts intend.
set(_gufo_sheetsage2_test_libs gufo_ext_core)
if(ENGINE_ENABLE_HIP)
  list(APPEND _gufo_sheetsage2_test_libs gufo_ext_hip)
endif()

gufo_extension_target(
  NAME sheetsage2_cpu_test
  SOURCES
    tests/cpu_test.cpp
  LINK_LIBRARIES
    gufo_sheetsage2
    gufo_ext_runtime
    ${_gufo_sheetsage2_test_libs}
)

if(TARGET sheetsage2_cpu_test)
  add_test(NAME sheetsage2.cpu COMMAND sheetsage2_cpu_test)
  set_tests_properties(sheetsage2.cpu PROPERTIES LABELS "sheetsage2;cpu")
endif()

gufo_extension_target(
  NAME sheetsage2_notation_test
  SOURCES
    tests/notation_test.cpp
  LINK_LIBRARIES
    gufo_sheetsage2
    gufo_ext_runtime
    ${_gufo_sheetsage2_test_libs}
)

if(TARGET sheetsage2_notation_test)
  add_test(NAME sheetsage2.notation COMMAND sheetsage2_notation_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/notation_golden.txt")
  set_tests_properties(sheetsage2.notation PROPERTIES LABELS "sheetsage2;cpu")
endif()

gufo_extension_target(
  NAME sheetsage2_export_test
  SOURCES
    tests/export_test.cpp
  LINK_LIBRARIES
    gufo_sheetsage2
    gufo_ext_runtime
    ${_gufo_sheetsage2_test_libs}
)

if(TARGET sheetsage2_export_test)
  add_test(NAME sheetsage2.export COMMAND sheetsage2_export_test)
  set_tests_properties(sheetsage2.export PROPERTIES LABELS "sheetsage2;cpu")
endif()

gufo_extension_target(
  NAME sheetsage2_hip_oracle_test
  SOURCES
    tests/hip_oracle_test.cpp
  LINK_LIBRARIES
    gufo_sheetsage2
    gufo_sheetsage2_hip
    gufo_ext_runtime
    ${_gufo_sheetsage2_test_libs}
    hip::host
)

if(TARGET sheetsage2_hip_oracle_test)
  add_test(NAME sheetsage2.oracle COMMAND sheetsage2_hip_oracle_test)
  set_tests_properties(sheetsage2.oracle PROPERTIES
    LABELS "sheetsage2;hip;gfx1151;external-model;slow"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE)
endif()

# Source extensions own installation of their additional data and notices.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/sheetsage2)
