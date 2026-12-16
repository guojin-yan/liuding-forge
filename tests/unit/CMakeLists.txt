# Unit test executables, one per framework module.

if(JYPPX_LIUDING_VISION_GPU_KERNELS AND TARGET jyppx::liuding::vision_ops)
    jyppx_add_gtest(jyppx_test_vision_gpu_roi
        LINK_TARGET jyppx::liuding::vision_ops vision/test_roi_gpu.cpp)
    jyppx_add_gtest(jyppx_test_vision_gpu_deformable
        LINK_TARGET jyppx::liuding::vision_ops vision/test_deformable_gpu.cpp)
    if(TARGET jyppx::liuding::vision_tasks)
        jyppx_add_gtest(jyppx_test_vision_gpu_yolo
            LINK_TARGET jyppx::liuding::vision_tasks vision/test_yolo_gpu.cpp)
        target_include_directories(jyppx_test_vision_gpu_yolo PRIVATE
            "${PROJECT_SOURCE_DIR}/src/jyppx/liuding/vision/ops")
        if(TARGET torch_hip)
            target_compile_definitions(jyppx_test_vision_gpu_yolo PRIVATE JYPPX_VISION_GPU_HIP=1)
        endif()
    endif()
    if(TARGET torch_hip)
        target_compile_definitions(jyppx_test_vision_gpu_roi PRIVATE JYPPX_VISION_GPU_HIP=1)
        target_compile_definitions(jyppx_test_vision_gpu_deformable PRIVATE JYPPX_VISION_GPU_HIP=1)
    endif()
endif()

if(JYPPX_LIUDING_TEST_MIGRAPHX)
    include("${PROJECT_SOURCE_DIR}/cmake/MIGraphXInterchangeTests.cmake")
endif()
if(TARGET jyppx::liuding::migraphx_runtime)
    add_executable(jyppx_test_migraphx_runtime deployment/migraphx_runtime/test_session.cpp
        deployment/migraphx_runtime/test_environment.cpp)
    target_link_libraries(jyppx_test_migraphx_runtime PRIVATE
        jyppx::liuding::migraphx_runtime jyppx_external_migraphx_hip GTest::gtest_main
        nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_migraphx_runtime)
    jyppx_add_torch_runtime_dependency(jyppx_test_migraphx_runtime)
    set(migraphx_test_prefix "${CMAKE_COMMAND}" -E env "MIGRAPHX_GPU_COMPILE_PARALLEL=1")
    if(WIN32)
        target_compile_definitions(jyppx_test_migraphx_runtime PRIVATE NOMINMAX)
        target_link_libraries(jyppx_test_migraphx_runtime PRIVATE psapi)
        string(REPLACE ";" "\\;" migraphx_test_path "${JYPPX_LIUDING_MIGRAPHX_ROOT}/bin;$ENV{PATH}")
        list(APPEND migraphx_test_prefix "PATH=${migraphx_test_path}")
    endif()
    add_test(NAME MIGraphXSession.RejectsInvalidOptionsBeforeDeviceDiscovery
        COMMAND ${migraphx_test_prefix} $<TARGET_FILE:jyppx_test_migraphx_runtime>
        --gtest_filter=MIGraphXSession.RejectsInvalidOptionsBeforeDeviceDiscovery)
    set_tests_properties(MIGraphXSession.RejectsInvalidOptionsBeforeDeviceDiscovery
        PROPERTIES LABELS "deployment;migraphx_runtime" TIMEOUT 30)
    foreach(contract IN ITEMS Roundtrip RequiresExactSchema RequiresExactTypes
            RejectsInvalidMetadata BoundsEncodedMetadata)
        add_test(NAME "MIGraphXEnvironment.${contract}"
            COMMAND ${migraphx_test_prefix} $<TARGET_FILE:jyppx_test_migraphx_runtime>
            "--gtest_filter=MIGraphXEnvironment.${contract}")
        set_tests_properties("MIGraphXEnvironment.${contract}" PROPERTIES
            LABELS "deployment;migraphx_runtime" TIMEOUT 30)
    endforeach()
    if(JYPPX_LIUDING_TEST_MIGRAPHX)
        add_test(NAME MIGraphXRuntimeInstalledConsumer
            COMMAND ${migraphx_test_prefix} "${Python3_EXECUTABLE}" -I -B
            "${PROJECT_SOURCE_DIR}/tests/scripts/verify_migraphx_install.py"
            --cmake "${CMAKE_COMMAND}" --ctest "${CMAKE_CTEST_COMMAND}"
            --source-root "${PROJECT_SOURCE_DIR}" --parent-build "${CMAKE_BINARY_DIR}"
            --fixtures "${JYPPX_LIUDING_MIGRAPHX_TEST_FIXTURE_DIR}")
        set_tests_properties(MIGraphXRuntimeInstalledConsumer PROPERTIES
            LABELS "deployment;migraphx_runtime;install;gpu" TIMEOUT 1200 RUN_SERIAL TRUE)
        target_compile_definitions(jyppx_test_migraphx_runtime PRIVATE
            JYPPX_MIGRAPHX_RUNTIME_FIXTURES="${JYPPX_LIUDING_MIGRAPHX_TEST_FIXTURE_DIR}"
            JYPPX_MIGRAPHX_RUNTIME_EVIDENCE="${CMAKE_BINARY_DIR}/evidence/migraphx-runtime")
        add_test(NAME MIGraphXEnvironmentGpu.ObservedIdentityAndDrift
            COMMAND ${migraphx_test_prefix} $<TARGET_FILE:jyppx_test_migraphx_runtime>
            --gtest_filter=MIGraphXEnvironmentGpu.ObservedIdentityAndDrift)
        set_tests_properties(MIGraphXEnvironmentGpu.ObservedIdentityAndDrift PROPERTIES
            LABELS "deployment;migraphx_runtime;gpu" TIMEOUT 600 RUN_SERIAL TRUE)
        foreach(index RANGE 0 3)
            add_test(NAME "MIGraphXSessionGpu.fixed_${index}"
                COMMAND ${migraphx_test_prefix} $<TARGET_FILE:jyppx_test_migraphx_runtime>
                "--gtest_filter=FixedArtifacts/MIGraphXSessionGpu.FixedReferenceOwnershipAndSerializedCalls/${index}")
            set_tests_properties("MIGraphXSessionGpu.fixed_${index}" PROPERTIES
                LABELS "deployment;migraphx_runtime;gpu" TIMEOUT 600 RUN_SERIAL TRUE)
        endforeach()
    endif()
endif()

if(TARGET jyppx::liuding::migraphx_serving)
    add_executable(jyppx_test_migraphx_serving deployment/migraphx_serving/test_backend.cpp
        "${JYPPX_TESTS_SOURCE_DIR}/test_utils/runtime_environment.cpp")
    target_link_libraries(jyppx_test_migraphx_serving PRIVATE
        jyppx::liuding::migraphx_serving GTest::gtest_main)
    jyppx_apply_instrumentation(jyppx_test_migraphx_serving)
    jyppx_add_torch_runtime_dependency(jyppx_test_migraphx_serving)
    if(WIN32)
        target_compile_definitions(jyppx_test_migraphx_serving PRIVATE NOMINMAX)
        target_link_libraries(jyppx_test_migraphx_serving PRIVATE psapi)
    endif()
    foreach(contract IN ITEMS ExplicitDeclarationContracts ExactFixedSchemas)
        add_test(NAME "MIGraphXServing.${contract}"
            COMMAND ${migraphx_test_prefix} $<TARGET_FILE:jyppx_test_migraphx_serving>
            "--gtest_filter=MIGraphXServing.${contract}")
        set_tests_properties("MIGraphXServing.${contract}" PROPERTIES
            LABELS "deployment;migraphx_serving" TIMEOUT 30)
    endforeach()
    if(JYPPX_LIUDING_TEST_MIGRAPHX)
        target_compile_definitions(jyppx_test_migraphx_serving PRIVATE
            JYPPX_MIGRAPHX_SERVING_FIXTURES="${JYPPX_LIUDING_MIGRAPHX_TEST_FIXTURE_DIR}"
            JYPPX_MIGRAPHX_SERVING_EVIDENCE="${CMAKE_BINARY_DIR}/evidence/migraphx-serving")
        foreach(contract IN ITEMS FixedLinear2OwnershipConcurrencyAndClose
                FixedLinear5OwnershipConcurrencyAndClose
                FixedResNet18Batch2OwnershipConcurrencyAndClose
                FixedResNet18Batch5OwnershipConcurrencyAndClose RejectsUnverifiedContractsAndBudgets
                CooperativeInterruptionsPreserveReadySession VersionPublicationRetainsLeasesAndRejectsBadWarmup)
            add_test(NAME "MIGraphXServingGpu.${contract}"
                COMMAND ${migraphx_test_prefix} $<TARGET_FILE:jyppx_test_migraphx_serving>
                "--gtest_filter=MIGraphXServingGpu.${contract}")
            set_tests_properties("MIGraphXServingGpu.${contract}" PROPERTIES
                LABELS "deployment;migraphx_serving;gpu" TIMEOUT 600 RUN_SERIAL TRUE)
        endforeach()
        add_test(NAME MIGraphXServingInstalledConsumer
            COMMAND ${migraphx_test_prefix} "${Python3_EXECUTABLE}" -I -B
            "${PROJECT_SOURCE_DIR}/tests/scripts/verify_migraphx_serving_install.py"
            --cmake "${CMAKE_COMMAND}" --ctest "${CMAKE_CTEST_COMMAND}"
            --source-root "${PROJECT_SOURCE_DIR}" --parent-build "${CMAKE_BINARY_DIR}"
            --fixtures "${JYPPX_LIUDING_MIGRAPHX_TEST_FIXTURE_DIR}")
        set_tests_properties(MIGraphXServingInstalledConsumer PROPERTIES
            LABELS "deployment;migraphx_serving;install;gpu" TIMEOUT 1200 RUN_SERIAL TRUE)
        foreach(index RANGE 0 1)
            add_test(NAME "MIGraphXServingInstalledResNet18.case_${index}"
                COMMAND ${migraphx_test_prefix} "${Python3_EXECUTABLE}" -I -B
                "${PROJECT_SOURCE_DIR}/tests/scripts/verify_migraphx_serving_install.py"
                --cmake "${CMAKE_COMMAND}" --ctest "${CMAKE_CTEST_COMMAND}"
                --source-root "${PROJECT_SOURCE_DIR}" --parent-build "${CMAKE_BINARY_DIR}"
                --fixtures "${JYPPX_LIUDING_MIGRAPHX_TEST_FIXTURE_DIR}"
                --model resnet18 --case "${index}")
            set_tests_properties("MIGraphXServingInstalledResNet18.case_${index}" PROPERTIES
                LABELS "deployment;migraphx_serving;install;gpu" TIMEOUT 1200 RUN_SERIAL TRUE)
        endforeach()
    endif()
endif()

if(TARGET jyppx::liuding::foundation)
jyppx_add_gtest(jyppx_test_foundation
    LINK_TARGET jyppx::liuding::foundation
    foundation/test_checkpoint.cpp
    foundation/test_foundation.cpp
    foundation/test_rng_checkpoint_participant.cpp
    foundation/test_sha256.cpp
    foundation/test_telemetry.cpp
)
# Exercise exactly the same byte/stream contracts without instruction dispatch,
# including on development machines whose CPU supports the native SHA path.
add_executable(jyppx_test_sha256_portable foundation/test_sha256.cpp
    "${PROJECT_SOURCE_DIR}/src/jyppx/liuding/foundation/sha256.cpp")
target_link_libraries(jyppx_test_sha256_portable PRIVATE
    jyppx::liuding::foundation GTest::gtest_main)
target_compile_definitions(jyppx_test_sha256_portable PRIVATE
    JYPPX_SHA256_FORCE_PORTABLE=1)
jyppx_apply_instrumentation(jyppx_test_sha256_portable)
gtest_discover_tests(jyppx_test_sha256_portable DISCOVERY_MODE PRE_TEST
    DISCOVERY_TIMEOUT 30 TEST_PREFIX "Portable/")
endif()

if(TARGET jyppx::liuding::core)
jyppx_add_gtest(jyppx_test_core
    LINK_TARGET jyppx::liuding::core
    core/test_core.cpp
)
if(WIN32 AND Python3_Interpreter_FOUND)
    add_executable(jyppx_test_runtime_lifecycle
        "${PROJECT_SOURCE_DIR}/tests/integration/runtime/lifecycle.cpp")
    target_link_libraries(jyppx_test_runtime_lifecycle PRIVATE jyppx::liuding::core)
    jyppx_apply_instrumentation(jyppx_test_runtime_lifecycle)
    jyppx_add_torch_runtime_dependency(jyppx_test_runtime_lifecycle)
    add_test(NAME NativeTorchRuntimeExit
        COMMAND "${Python3_EXECUTABLE}" -I -B
            "${PROJECT_SOURCE_DIR}/tests/scripts/test_torch_runtime_exit.py"
            --harness $<TARGET_FILE:jyppx_test_runtime_lifecycle>)
    set_tests_properties(NativeTorchRuntimeExit PROPERTIES
        LABELS "core;runtime;native;process;regression" TIMEOUT 180 RUN_SERIAL TRUE)
endif()
endif()

if(TARGET jyppx::liuding::interop)
jyppx_add_gtest(jyppx_test_interop_checkpoint_manifest
    LINK_TARGET jyppx::liuding::interop
    interop/test_checkpoint_manifest.cpp
)
jyppx_add_gtest(jyppx_test_interop_file_state_archive
    LINK_TARGET jyppx::liuding::interop
    interop/test_file_state_archive.cpp
)
jyppx_add_gtest(jyppx_test_interop_formats
    LINK_TARGET jyppx::liuding::interop
    interop/test_safetensors.cpp
    interop/test_weight_import_report.cpp
    interop/test_export_backend.cpp
    interop/test_model_bundle.cpp
)
if(TARGET jyppx::liuding::nn)
    jyppx_add_gtest(jyppx_test_torchscript_compatibility
        LINK_TARGET jyppx::liuding::interop
        interop/test_torchscript_compatibility.cpp)
    jyppx_add_gtest(jyppx_test_model_weight_import
        LINK_TARGET jyppx::liuding::interop
        interop/test_model_weight_import.cpp)
    # These interop tests exercise NN state and require the public runtime
    # bootstrap before querying accelerator availability or creating tensors.
    foreach(jyppx_interop_runtime_test IN ITEMS
            jyppx_test_torchscript_compatibility jyppx_test_model_weight_import)
        target_sources(${jyppx_interop_runtime_test} PRIVATE
            "${JYPPX_TESTS_SOURCE_DIR}/test_utils/runtime_environment.cpp")
    endforeach()
    if(JYPPX_LIUDING_TEST_CLI_CUDA)
        target_compile_definitions(jyppx_test_torchscript_compatibility PRIVATE JYPPX_LIUDING_TEST_TORCHSCRIPT_CUDA=1)
        target_compile_definitions(jyppx_test_model_weight_import PRIVATE JYPPX_LIUDING_TEST_MODEL_IMPORT_CUDA=1)
    endif()
endif()
if(JYPPX_SAFETENSORS_PYTHON)
    if(NOT EXISTS "${JYPPX_SAFETENSORS_PYTHON}")
        message(FATAL_ERROR "JYPPX_SAFETENSORS_PYTHON must name the locked CPython 3.11 executable")
    endif()
    add_executable(jyppx_test_safetensors_official interop/test_safetensors.cpp)
    target_link_libraries(jyppx_test_safetensors_official PRIVATE jyppx::liuding::interop GTest::gtest_main)
    target_compile_definitions(jyppx_test_safetensors_official PRIVATE JYPPX_SAFETENSORS_PYTHON_INTEROP=1)
    jyppx_apply_instrumentation(jyppx_test_safetensors_official)
    jyppx_add_torch_runtime_dependency(jyppx_test_safetensors_official)
    add_test(NAME OfficialSafeTensorsInterchange
        COMMAND "${JYPPX_SAFETENSORS_PYTHON}"
            "${PROJECT_SOURCE_DIR}/scripts/interop/verify_safetensors_interop.py"
            --cpp-test-executable $<TARGET_FILE:jyppx_test_safetensors_official>
            --work-dir "${CMAKE_BINARY_DIR}/evidence/safetensors-$<CONFIG>"
            --jyppx-commit "${JYPPX_GIT_COMMIT}")
    set_tests_properties(OfficialSafeTensorsInterchange PROPERTIES LABELS "interop;official;packaging" TIMEOUT 120)
endif()
endif()

if(TARGET jyppx::liuding::experiment)
jyppx_add_gtest(jyppx_test_local_devices
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_local_devices.cpp)
jyppx_add_gtest(jyppx_test_experiment_config
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_config.cpp
)
jyppx_add_gtest(jyppx_test_experiment_artifact_store
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_artifact_store.cpp
)
jyppx_add_gtest(jyppx_test_experiment_run_store
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_run_store.cpp
)
jyppx_add_gtest(jyppx_test_experiment_run_events
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_run_events.cpp
)
jyppx_add_gtest(jyppx_test_file_publication
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_file_publication.cpp
)
target_include_directories(jyppx_test_experiment_run_events SYSTEM PRIVATE "${jyppx_sqlite_SOURCE_DIR}")
jyppx_add_gtest(jyppx_test_experiment_telemetry
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_telemetry_exporters.cpp
)
target_link_libraries(jyppx_test_experiment_telemetry PRIVATE nlohmann_json::nlohmann_json)
jyppx_add_gtest(jyppx_test_experiment_evaluation
    LINK_TARGET jyppx::liuding::experiment
    experiment/test_evaluation.cpp
)
target_include_directories(jyppx_test_experiment_run_store SYSTEM PRIVATE
    "${jyppx_sqlite_SOURCE_DIR}"
)
endif()

if(TARGET jyppx::liuding::data)
jyppx_add_gtest(jyppx_test_data
    LINK_TARGET jyppx::liuding::data
    data/test_batch_memory.cpp
    data/test_batch_consumer_transform.cpp
    data/test_value_schema.cpp
    data/test_data_pipeline.cpp
    data/test_iterable_data_pipeline.cpp
    data/test_tensor_dataset.cpp
    data/test_samplers.cpp
    data/test_dataset_utils.cpp
    data/test_transforms.cpp
)
endif()

if(TARGET jyppx::liuding::data_image)
    jyppx_add_gtest(jyppx_test_image_batch_copy_stream
        LINK_TARGET jyppx::liuding::data_image
        data_image/test_image_batch_copy_stream.cpp)
    if(TARGET torch_hip OR TARGET torch_cuda)
        target_compile_definitions(jyppx_test_image_batch_copy_stream PRIVATE
            JYPPX_LIUDING_IMAGE_TEST_CUDA=1)
    endif()
    jyppx_add_gtest(jyppx_test_data_image_annotations
        LINK_TARGET jyppx::liuding::data_image
        data_image/test_annotations.cpp
        data_image/test_extended_annotations.cpp
        data_image/test_manifests.cpp
        data_image/test_decoder.cpp
        data_image/test_turbojpeg_decoder.cpp
        data_image/test_encoder.cpp
        data_image/test_output_sink.cpp
        data_image/test_mask_decoder.cpp
        data_image/test_pixel_spec.cpp
        data_image/test_geometry_trace.cpp
        data_image/test_sample_random.cpp
        data_image/test_joint_transform.cpp
        data_image/test_joint_regions.cpp
        data_image/test_image_batch.cpp
        data_image/test_batch_geometry.cpp
        data_image/test_image_dataset.cpp)
    if(JYPPX_LIUDING_DATA_IMAGE_TURBOJPEG)
        target_compile_definitions(jyppx_test_data_image_annotations PRIVATE JYPPX_LIUDING_TEST_TURBOJPEG=1)
    endif()
    if(TARGET torch_hip OR TARGET torch_cuda)
        target_compile_definitions(jyppx_test_data_image_annotations PRIVATE
            JYPPX_LIUDING_IMAGE_TEST_CUDA=1)
    endif()
endif()

if(TARGET jyppx::liuding::vision_render)
    jyppx_add_gtest(jyppx_test_vision_render
        LINK_TARGET jyppx::liuding::vision_render
        visualization/test_render.cpp)
endif()

if(TARGET jyppx::liuding::sdk)
jyppx_add_gtest(jyppx_test_optim
    optim/test_extreme_params.cpp
)
endif()

if(TARGET jyppx::liuding::optim)
if(TARGET jyppx::liuding::training)
jyppx_add_gtest(jyppx_test_optim_accelerator_matrix
    LINK_TARGET jyppx::liuding::optim
    optim/test_accelerator_matrix.cpp)
target_link_libraries(jyppx_test_optim_accelerator_matrix PRIVATE jyppx::liuding::training)
endif()

jyppx_add_gtest(jyppx_test_optim_adadelta_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_adadelta_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_adagrad_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_adagrad_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_lamb_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_lamb_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_sgd_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_sgd_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_adam_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_adam_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_adamw_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_adamw_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_nadam_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_nadam_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_rmsprop_adapter
    LINK_TARGET jyppx::liuding::optim
    optim/test_rmsprop_adapter.cpp
)

jyppx_add_gtest(jyppx_test_optim_step_lr_scheduler
    LINK_TARGET jyppx::liuding::optim
    optim/test_step_lr_scheduler.cpp
)

jyppx_add_gtest(jyppx_test_optim_composite_lr_scheduler
    LINK_TARGET jyppx::liuding::optim
    optim/test_composite_lr_scheduler.cpp
)

jyppx_add_gtest(jyppx_test_optim_epoch_lr_scheduler
    LINK_TARGET jyppx::liuding::optim
    optim/test_epoch_lr_scheduler.cpp
)

jyppx_add_gtest(jyppx_test_optim_event_lr_scheduler
    LINK_TARGET jyppx::liuding::optim
    optim/test_event_lr_scheduler.cpp
)

jyppx_add_gtest(jyppx_test_optim_linear_lr_scheduler
    LINK_TARGET jyppx::liuding::optim
    optim/test_linear_lr_scheduler.cpp
)
endif()

if(TARGET jyppx::liuding::nn)
jyppx_add_gtest(jyppx_test_nn_label_smoothing
    LINK_TARGET jyppx::liuding::nn
    nn/loss/test_label_smoothing_cross_entropy.cpp
)

jyppx_add_gtest(jyppx_test_nn_contrastive
    LINK_TARGET jyppx::liuding::nn
    nn/loss/test_contrastive_loss.cpp
)

jyppx_add_gtest(jyppx_test_nn_dice
    LINK_TARGET jyppx::liuding::nn
    nn/loss/test_dice_loss.cpp
)

jyppx_add_gtest(jyppx_test_nn_focal
    LINK_TARGET jyppx::liuding::nn
    nn/loss/test_focal_loss.cpp
)

jyppx_add_gtest(jyppx_test_nn_loss_reference_matrix
    LINK_TARGET jyppx::liuding::nn
    nn/loss/test_loss_reference_matrix.cpp
)

jyppx_add_gtest(jyppx_test_nn_model_adapter
    LINK_TARGET jyppx::liuding::nn
    nn/test_model_adapter.cpp
)

jyppx_add_gtest(jyppx_test_nn_model_checkpoint
    LINK_TARGET jyppx::liuding::nn
    nn/test_model_checkpoint_participant.cpp
    nn/model_checkpoint/record_function_observer.cpp
)
# RecordFunction is provided by Release LibTorch; isolate its NDEBUG-dependent
# header ABI in one test bridge without disabling project assertions/sanitizers.
set_source_files_properties(nn/model_checkpoint/record_function_observer.cpp
    PROPERTIES COMPILE_DEFINITIONS NDEBUG)
if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
    target_compile_definitions(jyppx_test_nn_model_checkpoint PRIVATE
        JYPPX_LIUDING_NN_CUDA_METRICS=1)
endif()
endif()

if(TARGET jyppx::liuding::training)
jyppx_add_gtest(jyppx_test_training_checkpoint
    LINK_TARGET jyppx::liuding::training
    training/test_checkpoint_coordinator.cpp
)
if(TARGET jyppx::liuding::interop)
jyppx_add_gtest(jyppx_test_training_durable_checkpoint
    LINK_TARGET jyppx::liuding::training
    training/test_file_checkpoint_store.cpp
    training/test_file_checkpoint_n1.cpp
    training/test_durable_training_recovery.cpp
)
endif()

jyppx_add_gtest(jyppx_test_training_scheduler_adapter
    LINK_TARGET jyppx::liuding::training
    training/test_scheduler_adapter.cpp
)

jyppx_add_gtest(jyppx_test_training_classification_metric
    LINK_TARGET jyppx::liuding::training
    training/test_classification_metric.cpp
)

jyppx_add_gtest(jyppx_test_training_segmentation_metric
    LINK_TARGET jyppx::liuding::training
    training/test_segmentation_metric.cpp
)
target_link_libraries(jyppx_test_training_segmentation_metric PRIVATE nlohmann_json::nlohmann_json)
jyppx_add_gtest(jyppx_test_training_detection_metric
    LINK_TARGET jyppx::liuding::training
    training/test_detection_metric.cpp)
target_link_libraries(jyppx_test_training_detection_metric PRIVATE nlohmann_json::nlohmann_json)
jyppx_add_gtest(jyppx_test_training_detection_evaluation
    LINK_TARGET jyppx::liuding::training
    training/evaluation/test_detection_evaluation.cpp)
if(TARGET jyppx::liuding::experiment)
    target_link_libraries(jyppx_test_training_detection_evaluation PRIVATE jyppx::liuding::experiment)
    target_compile_definitions(jyppx_test_training_detection_evaluation PRIVATE JYPPX_LIUDING_EVALUATION_REPORT_TEST=1)
endif()
jyppx_add_gtest(jyppx_test_training_segmentation_evaluation
    LINK_TARGET jyppx::liuding::training
    training/evaluation/test_segmentation_evaluation.cpp
)
if(TARGET jyppx::liuding::experiment)
    target_link_libraries(jyppx_test_training_segmentation_evaluation PRIVATE jyppx::liuding::experiment)
    target_compile_definitions(jyppx_test_training_segmentation_evaluation PRIVATE
        JYPPX_LIUDING_EVALUATION_REPORT_TEST=1)
endif()

jyppx_add_gtest(jyppx_test_training_spatial_evaluation_sessions
    LINK_TARGET jyppx::liuding::training
    training/evaluation/test_spatial_evaluation_sessions.cpp)
if(TARGET jyppx::liuding::experiment)
    target_link_libraries(jyppx_test_training_spatial_evaluation_sessions PRIVATE
        jyppx::liuding::experiment)
    target_compile_definitions(jyppx_test_training_spatial_evaluation_sessions PRIVATE
        JYPPX_LIUDING_EVALUATION_REPORT_TEST=1)
endif()

jyppx_add_gtest(jyppx_test_training_batch_norm_calibration
    LINK_TARGET jyppx::liuding::training
    training/test_batch_norm_calibration.cpp)
target_link_libraries(jyppx_test_training_batch_norm_calibration PRIVATE
    nlohmann_json::nlohmann_json)

jyppx_add_gtest(jyppx_test_training_classification_evaluation
    LINK_TARGET jyppx::liuding::training
    training/evaluation/test_classification_evaluation.cpp
    training/evaluation/test_classification_evaluation_session.cpp
)
if(TARGET jyppx::liuding::experiment)
    target_link_libraries(jyppx_test_training_classification_evaluation PRIVATE
        jyppx::liuding::experiment)
    target_compile_definitions(jyppx_test_training_classification_evaluation PRIVATE
        JYPPX_LIUDING_EVALUATION_REPORT_TEST=1)
endif()

if(TARGET jyppx::liuding::models AND TARGET jyppx::liuding::data_image
        AND TARGET jyppx::liuding::experiment)
    jyppx_add_gtest(jyppx_test_models_classification
        LINK_TARGET jyppx::liuding::models
        models/test_models_classification.cpp)
    target_link_libraries(jyppx_test_models_classification PRIVATE
        jyppx::liuding::training jyppx::liuding::data_image
        jyppx::liuding::experiment)
endif()

jyppx_add_gtest(jyppx_test_training_ranking_metric
    LINK_TARGET jyppx::liuding::training
    training/test_ranking_metric.cpp
)

if(TARGET jyppx::liuding::training AND TARGET jyppx::liuding::data_image AND TARGET jyppx::liuding::interop
        AND TARGET jyppx::liuding::optim AND TARGET jyppx::liuding::experiment)
    jyppx_add_gtest(jyppx_test_training_real_spatial_task
        LINK_TARGET jyppx::liuding::training
        training/test_real_spatial_task.cpp
        ${PROJECT_SOURCE_DIR}/examples/evaluation/segmentation/model/tiny_unet.cpp
        ENVIRONMENT "CUBLAS_WORKSPACE_CONFIG=:4096:8")
    target_link_libraries(jyppx_test_training_real_spatial_task PRIVATE
        jyppx::liuding::data_image jyppx::liuding::interop
        jyppx::liuding::optim jyppx::liuding::experiment
        nlohmann_json::nlohmann_json)
    if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
        target_compile_definitions(jyppx_test_training_real_spatial_task PRIVATE
            JYPPX_LIUDING_SPATIAL_CUDA_METRICS=1)
    endif()
    if(WIN32)
        target_link_libraries(jyppx_test_training_real_spatial_task PRIVATE psapi)
    endif()
endif()

jyppx_add_gtest(jyppx_test_training_callback_dispatcher
    LINK_TARGET jyppx::liuding::training
    training/test_callback_dispatcher.cpp
)

jyppx_add_gtest(jyppx_test_training_event_sink
    LINK_TARGET jyppx::liuding::training
    training/test_event_sink.cpp
    training/test_telemetry_adapter.cpp
)

jyppx_add_gtest(jyppx_test_training_single_device_strategy
    LINK_TARGET jyppx::liuding::training
    training/test_single_device_strategy.cpp
)

jyppx_add_gtest(jyppx_test_training_trainer
    LINK_TARGET jyppx::liuding::training
    training/test_trainer.cpp
)

jyppx_add_gtest(jyppx_test_training_diagnostics
    LINK_TARGET jyppx::liuding::training
    training/test_diagnostics.cpp
)
if(TARGET nlohmann_json::nlohmann_json)
    target_link_libraries(jyppx_test_training_diagnostics PRIVATE nlohmann_json::nlohmann_json)
    target_compile_definitions(jyppx_test_training_diagnostics PRIVATE JYPPX_LIUDING_TEST_DIAGNOSTIC_JSON=1)
endif()
if(TARGET jyppx::liuding::experiment)
    target_link_libraries(jyppx_test_training_diagnostics PRIVATE jyppx::liuding::experiment)
    target_compile_definitions(jyppx_test_training_diagnostics PRIVATE JYPPX_LIUDING_TEST_DIAGNOSTIC_STORE=1)
endif()
if(TARGET jyppx::liuding::interop)
    target_link_libraries(jyppx_test_training_diagnostics PRIVATE jyppx::liuding::interop)
endif()

jyppx_add_gtest(jyppx_test_training_amp
    LINK_TARGET jyppx::liuding::training
    training/test_amp.cpp
    training/test_grad_scaler_checkpoint_participant.cpp
    training/test_nan_inf.cpp
)
endif()

if(TARGET jyppx::liuding::sdk)
jyppx_add_gtest(jyppx_test_plan
    test_plan_completion.cpp
)
endif()

if(TARGET jyppx::liuding::training)
jyppx_add_gtest(jyppx_test_training
    LINK_TARGET jyppx::liuding::training
    training/test_accuracy.cpp
    training/test_metrics.cpp
)
endif()

if(TARGET jyppx::liuding::models)
    jyppx_add_gtest(jyppx_test_models_intermediates
        LINK_TARGET jyppx::liuding::models
        models/test_models_intermediates.cpp)
    add_executable(jyppx_test_dino_intermediates_reference EXCLUDE_FROM_ALL
        models/dino_intermediates_reference.cpp)
    target_link_libraries(jyppx_test_dino_intermediates_reference PRIVATE
        jyppx::liuding::models)
    jyppx_apply_instrumentation(jyppx_test_dino_intermediates_reference)
    jyppx_add_torch_runtime_dependency(jyppx_test_dino_intermediates_reference)
    set(models_test_environment)
    if(JYPPX_LIUDING_MODELS_REFERENCE_DIR)
        if(JYPPX_LIUDING_MODELS_REFERENCE_DIR MATCHES ";")
            message(FATAL_ERROR "JYPPX_LIUDING_MODELS_REFERENCE_DIR must be one directory")
        endif()
        foreach(reference_architecture IN ITEMS resnet18 resnet50
                mobilenet_v3_small mobilenet_v3_large transformer_encoder
                vit_small_patch14_dinov2 vit_base_patch14_dinov2
                vit_large_patch14_dinov2 vit_giant_patch14_dinov2)
            foreach(reference_role IN ITEMS state input output)
                set(reference_file "${reference_architecture}-${reference_role}.safetensors")
                if(NOT EXISTS "${JYPPX_LIUDING_MODELS_REFERENCE_DIR}/${reference_file}")
                    message(FATAL_ERROR "Missing official models fixture: ${reference_file}")
                endif()
            endforeach()
        endforeach()
        list(APPEND models_test_environment
             "JYPPX_LIUDING_MODELS_REFERENCE_DIR=${JYPPX_LIUDING_MODELS_REFERENCE_DIR}")
    endif()
    jyppx_add_gtest(jyppx_test_models_features
        LINK_TARGET jyppx::liuding::models
        models/test_model_features.cpp
    )
    jyppx_add_gtest(jyppx_test_models_heads
        LINK_TARGET jyppx::liuding::models
        models/test_model_heads.cpp
    )
    jyppx_add_gtest(jyppx_test_models_preprocessing
        LINK_TARGET jyppx::liuding::models
        models/test_model_preprocessing.cpp
    )
    jyppx_add_gtest(jyppx_test_models_pretrained
        LINK_TARGET jyppx::liuding::models
        models/test_models_pretrained.cpp
    )
    if(TARGET jyppx::liuding::optim)
        jyppx_add_gtest(jyppx_test_dinov2_pretrained_backward
            LINK_TARGET jyppx::liuding::models
            models/test_dinov2_pretrained_backward.cpp
            ENVIRONMENT "CUBLAS_WORKSPACE_CONFIG=:4096:8"
        )
        target_link_libraries(jyppx_test_dinov2_pretrained_backward PRIVATE
            jyppx::liuding::optim)
        if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
            target_compile_definitions(jyppx_test_dinov2_pretrained_backward PRIVATE
                JYPPX_LIUDING_PRETRAINED_CUDA_TESTS=1)
        endif()
    endif()
    if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
        target_compile_definitions(jyppx_test_models_pretrained PRIVATE
            JYPPX_LIUDING_PRETRAINED_CUDA_TESTS=1)
    endif()
    if(TARGET jyppx::liuding::data_image)
        target_link_libraries(jyppx_test_models_pretrained PRIVATE
            jyppx::liuding::data_image)
        target_compile_definitions(jyppx_test_models_pretrained PRIVATE
            JYPPX_LIUDING_PRETRAINED_IMAGE_TESTS=1)
    endif()
    if(TARGET jyppx::liuding::data_image)
        target_link_libraries(jyppx_test_models_preprocessing PRIVATE
            jyppx::liuding::data_image)
        target_compile_definitions(jyppx_test_models_preprocessing PRIVATE
            JYPPX_LIUDING_PREPROCESS_IMAGE_TESTS=1)
        if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
            target_compile_definitions(jyppx_test_models_preprocessing PRIVATE
                JYPPX_LIUDING_PREPROCESS_CUDA_TESTS=1)
        endif()
    endif()
    jyppx_add_gtest(jyppx_test_models
        LINK_TARGET jyppx::liuding::models
        models/test_models.cpp
        models/test_position_interpolation.cpp
        models/test_efficientnet_recomputation.cpp
        models/test_swin_derived.cpp
        ENVIRONMENT ${models_test_environment} "CUBLAS_WORKSPACE_CONFIG=:4096:8"
    )
    jyppx_add_gtest(jyppx_test_resnet_forward
        LINK_TARGET jyppx::liuding::models
        models/test_resnet_forward.cpp
        ENVIRONMENT "CUBLAS_WORKSPACE_CONFIG=:4096:8"
    )
    if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
        target_compile_definitions(jyppx_test_models PRIVATE
            JYPPX_LIUDING_MODELS_CUDA_METRICS=1)
    endif()
    # Keep independent reference gates visible even when fixtures are absent.
    # Each runtime gate reports its own missing asset/resource prerequisite.
    target_compile_definitions(jyppx_test_models PRIVATE
        JYPPX_LIUDING_MODELS_PYTHON_INTEROP=1)
    if(TARGET jyppx::liuding::training)
        jyppx_add_gtest(jyppx_test_models_amp
            LINK_TARGET jyppx::liuding::models
            models/test_models_amp.cpp
        )
        target_link_libraries(jyppx_test_models_amp PRIVATE
            jyppx::liuding::training)
        add_executable(jyppx_test_models_recovery
            models/test_models_recovery.cpp
        )
        target_link_libraries(jyppx_test_models_recovery PRIVATE
            jyppx::liuding::models jyppx::liuding::training GTest::gtest_main)
        jyppx_apply_instrumentation(jyppx_test_models_recovery)
        jyppx_add_torch_runtime_dependency(jyppx_test_models_recovery)
        gtest_discover_tests(jyppx_test_models_recovery
            DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 30
            TEST_LIST jyppx_dino_recovery_tests
            PROPERTIES RUN_SERIAL TRUE TIMEOUT 180
                ENVIRONMENT "CUBLAS_WORKSPACE_CONFIG=:4096:8")
        # Apply the larger checkpoint I/O timeout only to its explicit profile.
        # TEST_INCLUDE_FILES works with our CMake 3.18 minimum and runs after
        # the preceding discovery include has populated the test list.
        file(GENERATE
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/DinoRecoveryLimits.cmake"
            CONTENT [[
foreach(jyppx_dino_recovery_test IN LISTS jyppx_dino_recovery_tests)
    if(jyppx_dino_recovery_test MATCHES "/dinov3_convnext_large_")
        set_tests_properties("${jyppx_dino_recovery_test}" PROPERTIES TIMEOUT 360)
    elseif(jyppx_dino_recovery_test MATCHES "/(dinov3_vitl16(plus)?|dinov3_vith16plus|vit_large_patch14_dinov2)_")
        set_tests_properties("${jyppx_dino_recovery_test}" PROPERTIES TIMEOUT 600)
    endif()
endforeach()
]])
        set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
            "${CMAKE_CURRENT_BINARY_DIR}/DinoRecoveryLimits.cmake")
        if(TARGET torch_hip OR TARGET torch_cuda OR TORCH_CUDA_VERSION)
            target_compile_definitions(jyppx_test_models_amp PRIVATE
                JYPPX_LIUDING_MODELS_CUDA_METRICS=1)
            target_compile_definitions(jyppx_test_models_recovery PRIVATE
                JYPPX_LIUDING_MODELS_CUDA_METRICS=1)
        endif()
    endif()
endif()

if(TARGET jyppx::liuding::onnx_runtime)
    jyppx_add_gtest(jyppx_test_onnx_provider_options
        LINK_TARGET jyppx::liuding::onnx_runtime
        deployment/onnx_runtime/test_directml_options.cpp)
    target_include_directories(jyppx_test_onnx_provider_options PRIVATE "${PROJECT_SOURCE_DIR}/src")
    if(JYPPX_LIUDING_ONNX_RUNTIME_DIRECTML)
        target_compile_definitions(jyppx_test_onnx_provider_options PRIVATE JYPPX_TEST_ORT_DIRECTML=1)
    endif()
    jyppx_add_onnx_runtime_dependency(jyppx_test_onnx_provider_options)
endif()

if(JYPPX_LIUDING_TEST_DIRECTML)
    jyppx_add_gtest(jyppx_test_onnx_directml
        LINK_TARGET jyppx::liuding::models
        deployment/onnx_runtime/test_directml.cpp)
    target_link_libraries(jyppx_test_onnx_directml PRIVATE
        jyppx::liuding::onnx_export jyppx::liuding::onnx_runtime nlohmann_json::nlohmann_json)
    target_compile_definitions(jyppx_test_onnx_directml PRIVATE JYPPX_TEST_ORT_VERSION="${ONNXRuntime_VERSION}")
    jyppx_add_onnx_runtime_dependency(jyppx_test_onnx_directml)
endif()

if(TARGET jyppx::liuding::onnx_export)
    if(JYPPX_LIUDING_TEST_CLI_CUDA AND TARGET jyppx::liuding::core AND
       TARGET jyppx::liuding::onnx_runtime)
        jyppx_add_gtest(jyppx_test_accelerator_onnx
            LINK_TARGET jyppx::liuding::core
            deployment/onnx_export/test_accelerator_export.cpp)
        target_link_libraries(jyppx_test_accelerator_onnx PRIVATE
            jyppx::liuding::onnx_export jyppx::liuding::onnx_runtime)
        jyppx_add_onnx_runtime_dependency(jyppx_test_accelerator_onnx)
    endif()
    jyppx_add_gtest(jyppx_test_onnx_export
        LINK_TARGET jyppx::liuding::onnx_export
        deployment/onnx_export/test_exporter.cpp
        deployment/onnx_export/test_report.cpp
        deployment/onnx_export/test_generic_contracts.cpp)
    if(TARGET jyppx::liuding::onnx_runtime)
        target_sources(jyppx_test_onnx_export PRIVATE
            deployment/onnx_runtime/test_verification.cpp
            deployment/onnx_runtime/test_environment.cpp)
    endif()
    target_link_libraries(jyppx_test_onnx_export PRIVATE nlohmann_json::nlohmann_json)
    if(TARGET jyppx::liuding::nn AND TARGET jyppx::liuding::interop AND TARGET jyppx::liuding::experiment)
        target_sources(jyppx_test_onnx_export PRIVATE
            deployment/onnx_export/test_source_checkpoint.cpp)
        target_link_libraries(jyppx_test_onnx_export PRIVATE
            jyppx::liuding::nn jyppx::liuding::interop jyppx::liuding::experiment)
    endif()
    if(TARGET jyppx::liuding::models)
        target_link_libraries(jyppx_test_onnx_export PRIVATE jyppx::liuding::models)
        target_compile_definitions(jyppx_test_onnx_export PRIVATE
            JYPPX_LIUDING_TEST_ONNX_MODELS=1)
    endif()
    if(TARGET jyppx::liuding::onnx_runtime)
        target_link_libraries(jyppx_test_onnx_export PRIVATE
            jyppx::liuding::onnx_runtime ONNXRuntime::onnxruntime)
        target_compile_definitions(jyppx_test_onnx_export PRIVATE
            JYPPX_LIUDING_TEST_ONNX_RUNTIME=1 JYPPX_LIUDING_HAS_ONNX_RUNTIME=1
            JYPPX_LIUDING_TEST_GENERIC_ONNX_RUNTIME=1
            JYPPX_TEST_ORT_VERSION="${ONNXRuntime_VERSION}")
        if(JYPPX_LIUDING_ONNX_RUNTIME_DIRECTML)
            target_compile_definitions(jyppx_test_onnx_export PRIVATE JYPPX_TEST_ORT_DIRECTML=1)
        endif()
        jyppx_add_onnx_runtime_dependency(jyppx_test_onnx_export)
    endif()
endif()

if(JYPPX_LIUDING_ONNX_REFERENCE_PYTHON)
    if(NOT EXISTS "${JYPPX_LIUDING_ONNX_REFERENCE_PYTHON}")
        message(FATAL_ERROR "JYPPX_LIUDING_ONNX_REFERENCE_PYTHON must name the locked test interpreter")
    endif()
    if(TARGET jyppx::liuding::onnx_export AND TARGET jyppx::liuding::onnx_runtime
       AND TARGET jyppx::liuding::models)
        add_test(NAME OfficialNativeOnnxExport
            COMMAND "${JYPPX_LIUDING_ONNX_REFERENCE_PYTHON}"
                "${CMAKE_CURRENT_SOURCE_DIR}/deployment/onnx_export/verify_native_export.py"
                --cpp-executable $<TARGET_FILE:jyppx_test_onnx_export>
                --work-dir "${CMAKE_BINARY_DIR}/evidence/native-onnx-$<CONFIG>"
                --jyppx-commit "${JYPPX_GIT_COMMIT}" --require-cpp-ort)
        set_tests_properties(OfficialNativeOnnxExport PROPERTIES
            LABELS "deployment;onnx_export;official" TIMEOUT 600)
    endif()
    if(TARGET jyppx::liuding::onnx_runtime AND TARGET jyppx::liuding::interop)
        add_executable(jyppx_test_onnx_runtime_reference
            deployment/onnx_runtime/test_session.cpp)
        target_link_libraries(jyppx_test_onnx_runtime_reference PRIVATE
            jyppx::liuding::onnx_runtime
            jyppx::liuding::interop nlohmann_json::nlohmann_json GTest::gtest_main)
        target_compile_definitions(jyppx_test_onnx_runtime_reference PRIVATE
            JYPPX_TEST_ORT_VERSION="${ONNXRuntime_VERSION}")
        if(JYPPX_LIUDING_ONNX_RUNTIME_DIRECTML)
            target_compile_definitions(jyppx_test_onnx_runtime_reference PRIVATE JYPPX_TEST_ORT_DIRECTML=1)
        endif()
        set(JYPPX_ORT_REFERENCE_MODEL_ARGS)
        if(TARGET jyppx::liuding::models)
            target_link_libraries(jyppx_test_onnx_runtime_reference PRIVATE
                jyppx::liuding::models)
            target_compile_definitions(jyppx_test_onnx_runtime_reference PRIVATE
                JYPPX_LIUDING_TEST_ONNX_RUNTIME_MODELS=1)
            list(APPEND JYPPX_ORT_REFERENCE_MODEL_ARGS --require-native-models)
        endif()
        jyppx_apply_instrumentation(jyppx_test_onnx_runtime_reference)
        jyppx_add_torch_runtime_dependency(jyppx_test_onnx_runtime_reference)
        jyppx_add_onnx_runtime_dependency(jyppx_test_onnx_runtime_reference)
        add_test(NAME OfficialOnnxRuntimeInterchange
            COMMAND "${JYPPX_LIUDING_ONNX_REFERENCE_PYTHON}"
                "${CMAKE_CURRENT_SOURCE_DIR}/deployment/onnx_runtime/verify_onnx.py"
                --cpp-executable $<TARGET_FILE:jyppx_test_onnx_runtime_reference>
                --work-dir "${CMAKE_BINARY_DIR}/evidence/onnx-runtime-$<CONFIG>"
                --jyppx-commit "${JYPPX_GIT_COMMIT}"
                ${JYPPX_ORT_REFERENCE_MODEL_ARGS})
        set_tests_properties(OfficialOnnxRuntimeInterchange PROPERTIES
            LABELS "deployment;onnx_runtime;official" TIMEOUT 900)
    endif()
endif()

if(TARGET jyppx::liuding::serving)
    jyppx_add_gtest(jyppx_test_serving
        LINK_TARGET jyppx::liuding::serving
        serving/test_serving.cpp
    )
    jyppx_add_gtest(jyppx_test_serving_torchscript
        LINK_TARGET jyppx::liuding::serving
        serving/test_serving_torchscript.cpp
    )
endif()

if(TARGET jyppx::liuding::onnx_serving AND TARGET jyppx::liuding::onnx_export)
    jyppx_add_gtest(jyppx_test_onnx_serving
        LINK_TARGET jyppx::liuding::onnx_serving
        deployment/onnx_serving/test_backend.cpp)
    target_link_libraries(jyppx_test_onnx_serving PRIVATE
        jyppx::liuding::onnx_export nlohmann_json::nlohmann_json)
    if(JYPPX_LIUDING_TEST_DIRECTML)
        target_compile_definitions(jyppx_test_onnx_serving PRIVATE JYPPX_TEST_DIRECTML=1)
    endif()
    jyppx_add_onnx_runtime_dependency(jyppx_test_onnx_serving)
endif()

if(TARGET jyppx::liuding::bundle_signing)
    jyppx_add_gtest(jyppx_test_bundle_signing
        LINK_TARGET jyppx::liuding::bundle_signing
        deployment/bundle_signing/test_provider.cpp)
    target_link_libraries(jyppx_test_bundle_signing PRIVATE
        nlohmann_json::nlohmann_json OpenSSL::Crypto Threads::Threads)
endif()

if(JYPPX_LIUDING_PREPARE_FASHION_MNIST AND TARGET jyppx_dataset_preparation)
    # The private synthetic-contract adapter is never installed or linked into
    # the CLI; tests call the production converter unchanged.
    add_executable(jyppx_test_fashion_mnist_harness
        "${PROJECT_SOURCE_DIR}/tests/datasets/fashion_mnist_harness.cpp")
    target_link_libraries(jyppx_test_fashion_mnist_harness PRIVATE
        jyppx_dataset_preparation nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_fashion_mnist_harness)
    jyppx_add_torch_runtime_dependency(jyppx_test_fashion_mnist_harness)
    if(Python3_Interpreter_FOUND)
        add_test(NAME NativeFashionMnistContract
            COMMAND "${Python3_EXECUTABLE}"
                "${PROJECT_SOURCE_DIR}/tests/datasets/test_native_fashion_mnist.py"
                --harness $<TARGET_FILE:jyppx_test_fashion_mnist_harness>)
        set_tests_properties(NativeFashionMnistContract PROPERTIES
            LABELS "data;recipe;native;reference" TIMEOUT 600)
    endif()
endif()

if(JYPPX_LIUDING_PREPARE_CIFAR10 AND TARGET jyppx_dataset_preparation)
    jyppx_add_gtest(jyppx_test_cifar10_native
        LINK_TARGET jyppx_dataset_preparation
        "${PROJECT_SOURCE_DIR}/tests/datasets/test_cifar10_native.cpp")
    target_link_libraries(jyppx_test_cifar10_native PRIVATE nlohmann_json::nlohmann_json)
    target_compile_definitions(jyppx_test_cifar10_native PRIVATE
        JYPPX_LIUDING_CIFAR10_CONTRACT_FILE="${PROJECT_SOURCE_DIR}/recipes/image-classification/cifar10.dataset.json")
    add_executable(jyppx_test_cifar10_harness
        "${PROJECT_SOURCE_DIR}/tests/datasets/cifar10_harness.cpp")
    target_link_libraries(jyppx_test_cifar10_harness PRIVATE
        jyppx_dataset_preparation nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_cifar10_harness)
    jyppx_add_torch_runtime_dependency(jyppx_test_cifar10_harness)
    if(Python3_Interpreter_FOUND)
        set(_cifar10_check_arguments
            --harness $<TARGET_FILE:jyppx_test_cifar10_harness>
            --reference "${PROJECT_SOURCE_DIR}/tests/reference/cifar10.py"
            --repository "${PROJECT_SOURCE_DIR}")
        if(TARGET jyppx_cli_recipe_gate)
            list(APPEND _cifar10_check_arguments --cli $<TARGET_FILE:jyppx_cli_recipe_gate>)
        elseif(TARGET jyppx_cli)
            list(APPEND _cifar10_check_arguments --cli $<TARGET_FILE:jyppx_cli>)
        endif()
        if(JYPPX_LIUDING_BUILD_EXAMPLES)
            list(APPEND _cifar10_check_arguments --example $<TARGET_FILE:jyppx_cifar10_data>)
        endif()
        add_test(NAME NativeCifar10Preparation
            COMMAND "${Python3_EXECUTABLE}"
                "${PROJECT_SOURCE_DIR}/tests/datasets/test_native_cifar10.py"
                ${_cifar10_check_arguments})
        set_tests_properties(NativeCifar10Preparation PROPERTIES
            LABELS "data;recipe;native;reference" TIMEOUT 600 RUN_SERIAL TRUE)
        set(JYPPX_LIUDING_TEST_CIFAR10_ARCHIVE "" CACHE FILEPATH
            "Existing pinned official CIFAR-10 binary archive; opt-in full 60000 PNG comparison")
        if(JYPPX_LIUDING_TEST_CIFAR10_ARCHIVE)
            if(NOT EXISTS "${JYPPX_LIUDING_TEST_CIFAR10_ARCHIVE}")
                message(FATAL_ERROR "Configured official CIFAR-10 archive is missing")
            endif()
            add_test(NAME NativeCifar10Official
                COMMAND "${Python3_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/datasets/test_native_cifar10.py"
                    ${_cifar10_check_arguments}
                    --official-archive "${JYPPX_LIUDING_TEST_CIFAR10_ARCHIVE}" --official-only)
            set_tests_properties(NativeCifar10Official PROPERTIES
                LABELS "data;recipe;native;external-data;reference"
                TIMEOUT 7200 RUN_SERIAL TRUE)
        endif()
    endif()
endif()

if(JYPPX_LIUDING_PREPARE_MNIST AND TARGET jyppx_dataset_preparation)
    jyppx_add_gtest(jyppx_test_mnist_native
        LINK_TARGET jyppx_dataset_preparation
        "${PROJECT_SOURCE_DIR}/tests/datasets/test_mnist_native.cpp")
    target_link_libraries(jyppx_test_mnist_native PRIVATE nlohmann_json::nlohmann_json)
    target_compile_definitions(jyppx_test_mnist_native PRIVATE
        JYPPX_LIUDING_MNIST_MANIFEST="${PROJECT_SOURCE_DIR}/examples/mnist/dataset-manifest.json")
    add_executable(jyppx_test_mnist_harness
        "${PROJECT_SOURCE_DIR}/tests/datasets/mnist_harness.cpp")
    target_link_libraries(jyppx_test_mnist_harness PRIVATE
        jyppx_dataset_preparation nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_mnist_harness)
    jyppx_add_torch_runtime_dependency(jyppx_test_mnist_harness)
    if(Python3_Interpreter_FOUND)
        set(_mnist_native_arguments --harness $<TARGET_FILE:jyppx_test_mnist_harness>
            --repository "${PROJECT_SOURCE_DIR}")
        if(TARGET jyppx_cli_recipe_gate)
            list(APPEND _mnist_native_arguments --cli $<TARGET_FILE:jyppx_cli_recipe_gate>)
        elseif(TARGET jyppx_cli)
            list(APPEND _mnist_native_arguments --cli $<TARGET_FILE:jyppx_cli>)
        endif()
        if(JYPPX_LIUDING_BUILD_EXAMPLES)
            list(APPEND _mnist_native_arguments --example $<TARGET_FILE:jyppx_mnist_data>)
        endif()
        add_test(NAME NativeMnistPreparation
            COMMAND "${Python3_EXECUTABLE}"
                "${PROJECT_SOURCE_DIR}/tests/datasets/test_native_mnist.py"
                ${_mnist_native_arguments})
        set_tests_properties(NativeMnistPreparation PROPERTIES
            LABELS "data;native;examples;reference" TIMEOUT 600 RUN_SERIAL TRUE)
        set(JYPPX_LIUDING_TEST_MNIST_SOURCE "" CACHE PATH
            "Existing local pinned four-gzip MNIST source; opt-in full IDX reference")
        if(JYPPX_LIUDING_TEST_MNIST_SOURCE)
            if(NOT IS_DIRECTORY "${JYPPX_LIUDING_TEST_MNIST_SOURCE}")
                message(FATAL_ERROR "Configured official MNIST source directory is missing")
            endif()
            add_test(NAME NativeMnistOfficial
                COMMAND "${Python3_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/datasets/test_native_mnist.py"
                    ${_mnist_native_arguments} --official-only
                    --official-source "${JYPPX_LIUDING_TEST_MNIST_SOURCE}")
            set_tests_properties(NativeMnistOfficial PROPERTIES
                LABELS "data;native;external-data;reference" TIMEOUT 600 RUN_SERIAL TRUE)
        endif()
    endif()
endif()

option(JYPPX_LIUDING_TEST_MNIST_NETWORK
    "Explicitly allow a real HTTPS MNIST CLI acceptance download" OFF)
if(JYPPX_LIUDING_TEST_MNIST_NETWORK AND
   (NOT JYPPX_LIUDING_DOWNLOAD_MNIST OR NOT Python3_Interpreter_FOUND OR
    (NOT TARGET jyppx_cli_recipe_gate AND NOT TARGET jyppx_cli)))
    message(FATAL_ERROR "MNIST network acceptance needs DOWNLOAD_MNIST, a test-only Python checker and a CLI target")
endif()
if(JYPPX_LIUDING_DOWNLOAD_MNIST AND TARGET jyppx_dataset_preparation)
    jyppx_add_gtest(jyppx_test_mnist_download
        LINK_TARGET jyppx_dataset_preparation
        "${PROJECT_SOURCE_DIR}/tests/datasets/test_mnist_download.cpp")
    add_executable(jyppx_test_mnist_download_harness
        "${PROJECT_SOURCE_DIR}/tests/datasets/mnist_download_harness.cpp")
    target_link_libraries(jyppx_test_mnist_download_harness PRIVATE
        jyppx_dataset_preparation nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_mnist_download_harness)
    jyppx_add_torch_runtime_dependency(jyppx_test_mnist_download_harness)
endif()
if(TARGET jyppx_dataset_preparation AND Python3_Interpreter_FOUND AND
   (JYPPX_LIUDING_DOWNLOAD_MNIST OR TARGET jyppx_cli_recipe_gate OR TARGET jyppx_cli))
    set(_mnist_download_arguments --repository "${PROJECT_SOURCE_DIR}")
    if(TARGET jyppx_cli_recipe_gate)
        list(APPEND _mnist_download_arguments --cli $<TARGET_FILE:jyppx_cli_recipe_gate>)
    elseif(TARGET jyppx_cli)
        list(APPEND _mnist_download_arguments --cli $<TARGET_FILE:jyppx_cli>)
    endif()
    if(JYPPX_LIUDING_DOWNLOAD_MNIST)
        list(APPEND _mnist_download_arguments --network-enabled
            --harness $<TARGET_FILE:jyppx_test_mnist_download_harness>)
    endif()
    if(JYPPX_LIUDING_BUILD_EXAMPLES AND TARGET jyppx_mnist_data)
        list(APPEND _mnist_download_arguments --example $<TARGET_FILE:jyppx_mnist_data>)
    endif()
    add_test(NAME NativeMnistDownloadContract
        COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/datasets/test_mnist_download.py"
            ${_mnist_download_arguments})
    set_tests_properties(NativeMnistDownloadContract PROPERTIES
        LABELS "data;native;reference;offline" TIMEOUT 600 RUN_SERIAL TRUE)
    if(JYPPX_LIUDING_TEST_MNIST_NETWORK)
        add_test(NAME NativeMnistHttpsOfficial
            COMMAND "${Python3_EXECUTABLE}"
                "${PROJECT_SOURCE_DIR}/tests/datasets/test_mnist_download.py"
                ${_mnist_download_arguments} --network-only)
        set_tests_properties(NativeMnistHttpsOfficial PROPERTIES
            LABELS "data;native;network;external-data;reference"
            TIMEOUT 900 RUN_SERIAL TRUE)
    endif()
endif()

set(JYPPX_LIUDING_OCR_REFERENCE_DIR "" CACHE PATH
    "Optional pinned Paddle OCR reference fixtures for the differential test")
set(JYPPX_LIUDING_OCR_SMALL_DET_REFERENCE_DIR "" CACHE PATH
    "Optional pinned Paddle PP-OCRv6 small detector reference fixture")
set(JYPPX_LIUDING_OCR_MEDIUM_DET_REFERENCE_DIR "" CACHE PATH
    "Optional pinned Paddle PP-OCRv6 medium detector reference fixture")
if(TARGET jyppx::liuding::models_ocr)
    add_executable(jyppx_test_ppocrv6_tiny_rec
        vision/test_ppocrv6_tiny_rec.cpp
        "${JYPPX_TESTS_SOURCE_DIR}/test_utils/runtime_environment.cpp")
    target_link_libraries(jyppx_test_ppocrv6_tiny_rec PRIVATE
        jyppx::liuding::models_ocr GTest::gtest_main)
    jyppx_apply_instrumentation(jyppx_test_ppocrv6_tiny_rec)
    jyppx_add_torch_runtime_dependency(jyppx_test_ppocrv6_tiny_rec)
    add_test(NAME PpOcrTinyAdamGradientGuard
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.AdamGradientGuard)
    add_test(NAME PpOcrTinyAdamGradientGuardGpu
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.AdamGradientGuardGpu)
    set_tests_properties(PpOcrTinyAdamGradientGuard PROPERTIES LABELS "models_ocr;training;cpu")
    set_tests_properties(PpOcrTinyAdamGradientGuardGpu PROPERTIES
        LABELS "models_ocr;training;gpu" RUN_SERIAL TRUE
        SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
    if(JYPPX_OCR_DB_OBJECT)
        target_sources(jyppx_test_ppocrv6_tiny_rec PRIVATE vision/test_ocr_db_upsample.cpp)
        add_test(NAME PpOcrMediumDbUpsample
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrMedium.DbUpsample)
        set_tests_properties(PpOcrMediumDbUpsample PROPERTIES
            LABELS "models_ocr;training;gpu" RUN_SERIAL TRUE TIMEOUT 180
            SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
    endif()
    add_test(NAME PpOcrTinyDetectorStemPooling
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.DetectorStemPooling)
    add_test(NAME PpOcrTinyRejectsUnpinnedAssets
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.RejectsUnpinnedAssets)
    add_test(NAME PpOcrTinyRecognitionTraining
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.RecognitionTraining)
    add_test(NAME PpOcrSmallRecognitionTraining
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrSmall.RecognitionTraining)
    add_test(NAME PpOcrMediumRecognitionTraining
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrMedium.RecognitionTraining)
    add_test(NAME PpOcrTinyPaddleNrtrTraining
        COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.PaddleNrtrTraining)
    if(JYPPX_LIUDING_OCR_OPENCV)
        target_compile_definitions(jyppx_test_ppocrv6_tiny_rec PRIVATE JYPPX_TEST_OCR_PIPELINE)
        add_test(NAME PpOcrTinyDetectionPreprocessing
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.DetectionPreprocessing)
        add_test(NAME PpOcrTinyRecognitionPreprocessing
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.RecognitionPreprocessing)
        add_test(NAME PpOcrTinyDetectionTraining
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.DetectionTraining)
        add_test(NAME PpOcrSmallDetectionTraining
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrSmall.DetectionTraining)
        add_test(NAME PpOcrMediumDetectionTraining
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrMedium.DetectionTraining)
        if(TARGET jyppx_vision_cli AND Python3_Interpreter_FOUND)
            add_test(NAME PpOcrTinyCliOutputPaths
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_ocr_output_paths.py"
                    --cli $<TARGET_FILE:jyppx_vision_cli>)
            set_tests_properties(PpOcrTinyCliOutputPaths PROPERTIES
                LABELS "vision_tasks;training;integration;cpu" TIMEOUT 180)
        endif()
    endif()
    if(JYPPX_LIUDING_OCR_REFERENCE_DIR OR JYPPX_LIUDING_OCR_SMALL_DET_REFERENCE_DIR
       OR JYPPX_LIUDING_OCR_MEDIUM_DET_REFERENCE_DIR)
        if(NOT TARGET jyppx::liuding::interop)
            message(FATAL_ERROR "OCR reference tests require interop")
        endif()
        target_compile_definitions(jyppx_test_ppocrv6_tiny_rec PRIVATE JYPPX_TEST_OCR_REFERENCE)
        target_link_libraries(jyppx_test_ppocrv6_tiny_rec PRIVATE jyppx::liuding::interop)
    endif()
    if(JYPPX_LIUDING_OCR_MEDIUM_DET_REFERENCE_DIR)
        add_test(NAME PpOcrMediumDetectorReference
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrMedium.DetectorReference
            WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_MEDIUM_DET_REFERENCE_DIR}")
        add_test(NAME PpOcrMediumDetectorTrainingInitialization
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrMedium.DetectorTrainingInitialization
            WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_MEDIUM_DET_REFERENCE_DIR}")
        set_tests_properties(PpOcrMediumDetectorReference PpOcrMediumDetectorTrainingInitialization PROPERTIES
            LABELS "models_ocr;reference;cpu")
    endif()
    if(JYPPX_LIUDING_OCR_SMALL_DET_REFERENCE_DIR)
        add_test(NAME PpOcrSmallDetectorReference
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrSmall.DetectorReference
            WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_SMALL_DET_REFERENCE_DIR}")
        add_test(NAME PpOcrSmallDetectorTrainingInitialization
            COMMAND jyppx_test_ppocrv6_tiny_rec
                --gtest_filter=PpOcrSmall.DetectorTrainingInitialization
            WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_SMALL_DET_REFERENCE_DIR}")
        set_tests_properties(PpOcrSmallDetectorTrainingInitialization PROPERTIES
            LABELS "models_ocr;reference;cpu")
        if(TARGET jyppx_vision_cli AND Python3_Interpreter_FOUND AND JYPPX_LIUDING_OCR_OPENCV)
            add_test(NAME PpOcrSmallDetectorTrainingInitializationCli
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_ocr_output_paths.py"
                    --cli $<TARGET_FILE:jyppx_vision_cli>
                    --small-det-weights "${JYPPX_LIUDING_OCR_SMALL_DET_REFERENCE_DIR}/detector.pdiparams")
            set_tests_properties(PpOcrSmallDetectorTrainingInitializationCli PROPERTIES
                LABELS "vision_tasks;training;integration;cpu;reference" TIMEOUT 300)
        endif()
    endif()
    if(JYPPX_LIUDING_OCR_REFERENCE_DIR)
        add_test(NAME PpOcrTinyPaddleReference
            COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.PaddleReference
            WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_REFERENCE_DIR}")
        if(EXISTS "${JYPPX_LIUDING_OCR_REFERENCE_DIR}/detector_forward.safetensors")
            add_test(NAME PpOcrTinyDetectorReference
                COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.DetectorReference
                WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_REFERENCE_DIR}")
        endif()
        if(EXISTS "${JYPPX_LIUDING_OCR_REFERENCE_DIR}/training_loss.safetensors")
            add_test(NAME PpOcrTinyTrainingLossReference
                COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.TrainingLossReference
                WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_REFERENCE_DIR}")
        endif()
        if(JYPPX_LIUDING_OCR_OPENCV)
            if(EXISTS "${JYPPX_LIUDING_OCR_REFERENCE_DIR}/pipeline_image.safetensors")
                add_test(NAME PpOcrTinyWholeImage
                    COMMAND jyppx_test_ppocrv6_tiny_rec --gtest_filter=PpOcrTiny.WholeImage
                    WORKING_DIRECTORY "${JYPPX_LIUDING_OCR_REFERENCE_DIR}")
            endif()
        endif()
    endif()
endif()

if(TARGET jyppx::liuding::vision_tasks AND TARGET jyppx::liuding::models_yolo
   AND TARGET jyppx::liuding::models_vision)
    jyppx_add_gtest(jyppx_test_vision_contracts
        LINK_TARGET jyppx::liuding::vision_tasks
        vision/test_contracts.cpp vision/test_data_preparation.cpp
        vision/test_rtdetr_preparation.cpp
        vision/test_opencv_preparation.cpp
        vision/test_yolo_original.cpp
        vision/test_rtdetr_results.cpp
        vision/test_rtdetr_validation.cpp
        vision/test_yolo_validation.cpp
        vision/test_training_tail.cpp
        vision/test_content_identity.cpp
        vision/test_ema.cpp
        vision/test_yolo_numerics.cpp vision/test_segmentation_assignment.cpp
        vision/test_segmentation_supervision.cpp
        vision/test_task_indices.cpp
        vision/test_segmentation_profile.cpp
        vision/test_segmentation_projection.cpp
        vision/test_musgd.cpp)
    jyppx_add_gtest(jyppx_test_musgd_capture
        LINK_TARGET jyppx::liuding::vision_tasks
        vision/test_musgd_capture.cpp
        ENVIRONMENT "TORCH_BLAS_PREFER_HIPBLASLT=0")
    target_link_libraries(jyppx_test_musgd_capture PRIVATE
        nlohmann_json::nlohmann_json)
    jyppx_add_gtest(jyppx_test_pose_flow_capture
        LINK_TARGET jyppx::liuding::vision_tasks
        vision/test_pose_flow_capture.cpp
        ENVIRONMENT "TORCH_BLAS_PREFER_HIPBLASLT=0")
    target_link_libraries(jyppx_test_pose_flow_capture PRIVATE
        nlohmann_json::nlohmann_json)
    if(JYPPX_LIUDING_VISION_OPENCV)
        target_compile_definitions(jyppx_test_vision_contracts PRIVATE JYPPX_TEST_VISION_OPENCV=1)
    endif()
    target_link_libraries(jyppx_test_vision_contracts PRIVATE
        jyppx::liuding::vision_ops nlohmann_json::nlohmann_json)
    jyppx_add_gtest(jyppx_test_vision_models
        LINK_TARGET jyppx::liuding::vision_tasks
        vision/test_models.cpp)
    if(TARGET jyppx::liuding::models_rcnn)
        jyppx_add_gtest(jyppx_test_mask_rcnn
            LINK_TARGET jyppx::liuding::vision_tasks
            vision/test_mask_rcnn.cpp)
    endif()
    if(TARGET torch_cuda)
        target_compile_definitions(jyppx_test_vision_models PRIVATE
            JYPPX_TEST_VISION_CUDA_DEVICE=1)
    endif()
    add_executable(jyppx_test_vision_amp_recovery
        vision/test_amp_overflow_recovery.cpp
        "${JYPPX_TESTS_SOURCE_DIR}/test_utils/runtime_environment.cpp")
    target_link_libraries(jyppx_test_vision_amp_recovery PRIVATE
        jyppx::liuding::vision_tasks GTest::gtest_main)
    jyppx_apply_instrumentation(jyppx_test_vision_amp_recovery)
    jyppx_add_torch_runtime_dependency(jyppx_test_vision_amp_recovery)
    gtest_discover_tests(jyppx_test_vision_amp_recovery
        DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 30
        PROPERTIES RUN_SERIAL TRUE TIMEOUT 600)
    add_executable(jyppx_test_vision_reference EXCLUDE_FROM_ALL
        vision/reference_probe.cpp)
    target_link_libraries(jyppx_test_vision_reference PRIVATE
        jyppx::liuding::vision_tasks nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_vision_reference)
    jyppx_add_torch_runtime_dependency(jyppx_test_vision_reference)
    if(TARGET jyppx_vision_cli AND Python3_Interpreter_FOUND)
        add_test(NAME VisionCliSelectionExplanation
            COMMAND "${Python3_EXECUTABLE}" -B
                "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_selection_explanation.py"
                --cli $<TARGET_FILE:jyppx_vision_cli>)
        set_tests_properties(VisionCliSelectionExplanation PROPERTIES
            LABELS "vision_tasks;integration;cpu" TIMEOUT 180)
        set(vision_workflow_options)
        if(TARGET jyppx::liuding::onnx_export AND TARGET jyppx::liuding::onnx_runtime)
            add_executable(jyppx_test_vision_export vision/export_probe.cpp)
            target_link_libraries(jyppx_test_vision_export PRIVATE
                jyppx::liuding::vision_tasks jyppx::liuding::onnx_runtime nlohmann_json::nlohmann_json)
            jyppx_apply_instrumentation(jyppx_test_vision_export)
            jyppx_add_torch_runtime_dependency(jyppx_test_vision_export)
            list(APPEND vision_workflow_options --onnx --probe $<TARGET_FILE:jyppx_test_vision_export>)
        endif()
        add_test(NAME VisionCliCpuWorkflow
            COMMAND "${Python3_EXECUTABLE}" -B
                "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_workflow.py"
                --cli $<TARGET_FILE:jyppx_vision_cli> ${vision_workflow_options})
        set_tests_properties(VisionCliCpuWorkflow PROPERTIES
            LABELS "vision_tasks;training;integration;recovery;cpu" TIMEOUT 600 RUN_SERIAL TRUE)
        foreach(extension_case IN ITEMS semantic depth reid simmim fast_rcnn rtdetr
                fcos ssd text visual prompt_free text_segment world distillation)
            add_test(NAME VisionExtensionCpu_${extension_case}
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_extension_workflow.py"
                    --cli $<TARGET_FILE:jyppx_vision_cli> --case ${extension_case}
                    ${vision_workflow_options})
            set_tests_properties(VisionExtensionCpu_${extension_case} PROPERTIES
                LABELS "vision_tasks;training;integration;recovery;cpu" TIMEOUT 900 RUN_SERIAL TRUE)
        endforeach()
        foreach(spatial_task IN ITEMS detect segment pose obb)
            set(spatial_architecture yolo26n)
            set(spatial_extra)
            if(spatial_task STREQUAL "detect")
                set(spatial_architecture yolov8n)
                list(APPEND spatial_extra --extended)
            endif()
            set(spatial_name "VisionSpatialCpu_${spatial_task}_${spatial_architecture}")
            add_test(NAME ${spatial_name}
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_spatial_workflow.py"
                    --cli $<TARGET_FILE:jyppx_vision_cli>
                    --architecture ${spatial_architecture} --task ${spatial_task}
                    ${spatial_extra} ${vision_workflow_options})
            set_tests_properties(${spatial_name} PROPERTIES
                LABELS "vision_tasks;training;integration;recovery;cpu" TIMEOUT 600 RUN_SERIAL TRUE)
        endforeach()
        set(spatial_detection_architectures yolov5n)
        if(TARGET jyppx::liuding::models_rcnn)
            list(APPEND spatial_detection_architectures faster_rcnn_resnet50_fpn)
        endif()
        foreach(spatial_architecture IN LISTS spatial_detection_architectures)
            set(spatial_name "VisionSpatialCpu_detect_${spatial_architecture}")
            add_test(NAME ${spatial_name}
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_spatial_workflow.py"
                    --cli $<TARGET_FILE:jyppx_vision_cli>
                    --architecture ${spatial_architecture} ${vision_workflow_options})
            set_tests_properties(${spatial_name} PROPERTIES
                LABELS "vision_tasks;training;integration;recovery;cpu" TIMEOUT 600 RUN_SERIAL TRUE)
        endforeach()
        if(JYPPX_LIUDING_TEST_CLI_CUDA)
            add_test(NAME VisionSpatialCuda_detect_yolo26n_float16
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_spatial_workflow.py"
                    --cli $<TARGET_FILE:jyppx_vision_cli> --architecture yolo26n
                    --device cuda:0 --precision cuda_float16 ${vision_workflow_options})
            set_tests_properties(VisionSpatialCuda_detect_yolo26n_float16 PROPERTIES
                LABELS "vision_tasks;training;integration;recovery;cuda" TIMEOUT 600 RUN_SERIAL TRUE)
            foreach(precision IN ITEMS full cuda_float16)
                add_test(NAME VisionCliCudaWorkflow_${precision}
                    COMMAND "${Python3_EXECUTABLE}" -B
                        "${PROJECT_SOURCE_DIR}/tests/integration/vision/test_workflow.py"
                        --cli $<TARGET_FILE:jyppx_vision_cli> --device cuda:0
                        --precision ${precision} ${vision_workflow_options})
                set_tests_properties(VisionCliCudaWorkflow_${precision} PROPERTIES
                    LABELS "vision_tasks;training;integration;recovery;cuda" TIMEOUT 600 RUN_SERIAL TRUE)
            endforeach()
        endif()
    endif()
endif()

if(TARGET jyppx::liuding::telemetry_native)
    jyppx_add_gtest(jyppx_test_native_tensorboard
        LINK_TARGET jyppx::liuding::telemetry_native
        experiment/test_tensorboard.cpp)
endif()

if(TARGET jyppx::liuding::telemetry_native)
    jyppx_add_gtest(jyppx_test_otlp_projection
        LINK_TARGET jyppx::liuding::telemetry_native
        experiment/test_otlp_projection.cpp)
    target_include_directories(jyppx_test_otlp_projection PRIVATE
        "${PROJECT_SOURCE_DIR}/src/jyppx/liuding/telemetry_native/detail")
endif()

if(TARGET jyppx::liuding::telemetry_http)
    jyppx_add_gtest(jyppx_test_otlp_http
        LINK_TARGET jyppx::liuding::telemetry_http
        experiment/test_otlp_http.cpp)
    add_executable(jyppx_test_otlp_http_harness
        "${PROJECT_SOURCE_DIR}/tests/integration/telemetry_http/harness.cpp")
    target_link_libraries(jyppx_test_otlp_http_harness PRIVATE
        jyppx::liuding::telemetry_http Threads::Threads)
    jyppx_apply_instrumentation(jyppx_test_otlp_http_harness)
    jyppx_add_torch_runtime_dependency(jyppx_test_otlp_http_harness)
    add_test(NAME NativeOtlpHttpFraming
        COMMAND "${Python3_EXECUTABLE}" -I -B
            "${PROJECT_SOURCE_DIR}/tests/scripts/test_native_otlp_http_framing.py"
            --harness $<TARGET_FILE:jyppx_test_otlp_http_harness>
            --work-dir "${CMAKE_CURRENT_BINARY_DIR}/http-framing")
    set_tests_properties(NativeOtlpHttpFraming PROPERTIES
        LABELS "experiment;telemetry;otlp;native;loopback"
        TIMEOUT 120 RUN_SERIAL TRUE)
    add_executable(jyppx_test_otlp_http_cancellation
        "${PROJECT_SOURCE_DIR}/tests/integration/telemetry_http/cancellation.cpp")
    target_link_libraries(jyppx_test_otlp_http_cancellation PRIVATE
        jyppx::liuding::telemetry_http Threads::Threads)
    if(WIN32)
        target_link_libraries(jyppx_test_otlp_http_cancellation PRIVATE Rpcrt4 Ws2_32)
    endif()
    jyppx_apply_instrumentation(jyppx_test_otlp_http_cancellation)
    jyppx_add_torch_runtime_dependency(jyppx_test_otlp_http_cancellation)
    add_test(NAME NativeOtlpHttpCancellation
        COMMAND "${Python3_EXECUTABLE}" -I -B
            "${PROJECT_SOURCE_DIR}/tests/scripts/test_native_http_cancellation.py"
            --harness $<TARGET_FILE:jyppx_test_otlp_http_cancellation>)
    set_tests_properties(NativeOtlpHttpCancellation PROPERTIES
        LABELS "experiment;telemetry;otlp;native;cancellation;loopback"
        TIMEOUT 180 RUN_SERIAL TRUE)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE
            "/etc/ssl/certs/ca-certificates.crt" CACHE FILEPATH
            "Default trust file of the selected curl SDK; isolated TLS tests only")
        if(NOT IS_ABSOLUTE "${JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE}" OR
           NOT EXISTS "${JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE}" OR
           IS_DIRECTORY "${JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE}")
            message(FATAL_ERROR "Native TLS tests require an existing absolute JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE matching the curl SDK default trust file")
        endif()
        add_test(NAME NativeOtlpHttpTrustedTls
            COMMAND "${Python3_EXECUTABLE}" -I -B
                "${PROJECT_SOURCE_DIR}/tests/scripts/test_native_otlp_trusted_tls.py"
                --harness $<TARGET_FILE:jyppx_test_otlp_http_harness>
                --work-dir "${CMAKE_CURRENT_BINARY_DIR}/trusted-tls"
                --system-ca-bundle "${JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE}")
        set_tests_properties(NativeOtlpHttpTrustedTls PROPERTIES
            LABELS "experiment;telemetry;otlp;native;tls;loopback"
            TIMEOUT 120 RUN_SERIAL TRUE)
        add_test(NAME NativeOtlpHttpTrustedDns
            COMMAND "${Python3_EXECUTABLE}" -I -B
                "${PROJECT_SOURCE_DIR}/tests/scripts/test_native_otlp_trusted_tls.py"
                --harness $<TARGET_FILE:jyppx_test_otlp_http_harness>
                --work-dir "${CMAKE_CURRENT_BINARY_DIR}/trusted-dns"
                --system-ca-bundle "${JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE}"
                --endpoint-host localhost)
        set_tests_properties(NativeOtlpHttpTrustedDns PROPERTIES
            LABELS "experiment;telemetry;otlp;native;tls;loopback"
            TIMEOUT 120 RUN_SERIAL TRUE)
        add_test(NAME NativeOtlpHttpTrustedTlsCancellation
            COMMAND "${Python3_EXECUTABLE}" -I -B
                "${PROJECT_SOURCE_DIR}/tests/scripts/test_native_http_cancellation_tls.py"
                --harness $<TARGET_FILE:jyppx_test_otlp_http_cancellation>
                --work-dir "${CMAKE_CURRENT_BINARY_DIR}/trusted-tls-cancellation"
                --system-ca-bundle "${JYPPX_LIUDING_TELEMETRY_HTTP_TEST_CA_BUNDLE}")
        set_tests_properties(NativeOtlpHttpTrustedTlsCancellation PROPERTIES
            LABELS "experiment;telemetry;otlp;native;tls;cancellation;loopback"
            TIMEOUT 180 RUN_SERIAL TRUE)
    endif()
    if(JYPPX_TELEMETRY_PYTHON)
        add_test(NAME NativeOtlpHttpWireContract
            COMMAND "${JYPPX_TELEMETRY_PYTHON}" -I -B
                "${PROJECT_SOURCE_DIR}/tests/scripts/test_native_otlp_http.py"
                --harness $<TARGET_FILE:jyppx_test_otlp_http_harness>)
        set_tests_properties(NativeOtlpHttpWireContract PROPERTIES
            LABELS "experiment;telemetry;otlp;native;reference;loopback"
            TIMEOUT 180 RUN_SERIAL TRUE)
    elseif(JYPPX_LIUDING_TEST_OFFICIAL_TELEMETRY)
        message(FATAL_ERROR "Native HTTP wire acceptance requires the locked independent JYPPX_TELEMETRY_PYTHON checker")
    endif()
endif()

if(TARGET jyppx::liuding::models_vision AND TARGET jyppx::liuding::vision_tasks)
    jyppx_add_gtest(jyppx_test_dense_reference
        LINK_TARGET jyppx::liuding::vision_tasks
        vision/test_dense_reference.cpp
        ENVIRONMENT "TORCH_BLAS_PREFER_HIPBLASLT=0")
    target_link_libraries(jyppx_test_dense_reference PRIVATE
        jyppx::liuding::models_vision nlohmann_json::nlohmann_json)
    target_compile_definitions(jyppx_test_dense_reference PRIVATE
        "JYPPX_DENSE_REFERENCE_FIXTURE=\"${CMAKE_CURRENT_SOURCE_DIR}/vision/reference/dense_training.json\"")
    add_executable(jyppx_test_vision_extension_probe EXCLUDE_FROM_ALL vision/extension_probe.cpp)
    set_target_properties(jyppx_test_vision_extension_probe PROPERTIES
        OUTPUT_NAME liuding-forge-test-vision-extension-probe)
    target_link_libraries(jyppx_test_vision_extension_probe PRIVATE
        jyppx::liuding::vision_tasks jyppx::liuding::models_vision jyppx::liuding::vision_ops
        jyppx::liuding::interop nlohmann_json::nlohmann_json)
    jyppx_apply_instrumentation(jyppx_test_vision_extension_probe)
    jyppx_add_torch_runtime_dependency(jyppx_test_vision_extension_probe)
    if(TARGET jyppx_liuding_onnx_runtime)
        target_compile_definitions(jyppx_test_vision_extension_probe PRIVATE JYPPX_VISION_SMOKE_ONNX=1)
        target_link_libraries(jyppx_test_vision_extension_probe PRIVATE jyppx::liuding::onnx_runtime)
        jyppx_add_onnx_runtime_dependency(jyppx_test_vision_extension_probe)
    endif()
endif()
